"""Kernels for the specific storage and arithmetic of the pinned MAGI release."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def _act(G,U,Y,n,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    g=tl.load(G+i,i<n,0.).to(tl.float32)
    u=tl.load(U+i,i<n,0.).to(tl.float32)
    g=tl.minimum(g,7.)
    u=tl.minimum(tl.maximum(u,-7.),7.)
    denominator=1.+libdevice.exp(-1.702*g)
    sigmoid=tl.div_rn(tl.full((B,),1.,tl.float32),denominator)
    tl.store(Y+i,(g*sigmoid)*(u+1.),i<n)

def activation(gate,up):
    assert gate.is_contiguous() and up.is_contiguous() and gate.shape==up.shape
    y=torch.empty_like(gate)
    n=gate.numel()
    _act[(triton.cdiv(n,1024),)](gate,up,y,n,1024,num_warps=4,enable_fp_fusion=False)
    return y

@triton.jit
def _fp4(v):
    mag=v & 7
    m=mag.to(tl.float32)
    u=tl.where(mag<=4,0.5*m,tl.where(mag==5,3.,(m-4.)*2.))
    sign=(v.to(tl.int32) & 8)<<28
    return (u.to(tl.int32,bitcast=True) | sign).to(tl.float32,bitcast=True)

@triton.jit
def _unpack(P,S,G,Y,N:tl.constexpr,K2:tl.constexpr,B:tl.constexpr):
    # Tiles fit in signed int32, including the address of the last output.
    i=tl.program_id(0)*B+tl.arange(0,B)
    r=i//K2
    c=(i%K2)//8
    cols:tl.constexpr=K2//8
    idx=(r//128)*(128*cols)+(c//4)*512+(r%32)*16+((r//32)%4)*4+c%4
    scale=tl.load(S+idx).to(tl.float32)*tl.load(G+r//N)
    byte=tl.load(P+i)
    hi=_fp4(byte>>4)*scale
    lo=_fp4(byte)*scale
    out=tl.interleave(hi,lo)
    j=tl.program_id(0)*(B*2)+tl.arange(0,B*2)
    tl.store(Y+j,out)

def unpack_into(dst,codes,scales,g):
    n,k2=codes.shape[-2:]
    assert codes.numel()*2==dst.numel()<2**31
    assert codes.numel()==scales.numel()*8==g.numel()*n*k2
    assert n%128==0 and k2%32==0 and codes.numel()%1024==0
    assert scales.dtype==torch.float8_e4m3fn and dst.dtype==torch.bfloat16
    assert all(v.is_contiguous() for v in (dst,codes,scales,g))
    _unpack[(codes.numel()//1024,)](codes,scales,g,dst,n,k2,1024,num_warps=4)

@triton.jit
def _post(S,O,P,R,Y,C:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)//(C//B)
    col=(tl.program_id(0)%(C//B))*B+tl.arange(0,B)
    base=row*(4*C)+col
    x0=tl.load(S+base).to(tl.float32)
    x1=tl.load(S+base+C).to(tl.float32)
    x2=tl.load(S+base+2*C).to(tl.float32)
    x3=tl.load(S+base+3*C).to(tl.float32)
    z=tl.load(O+row*C+col).to(tl.float32)
    for k in tl.static_range(4):
        a=R+row*16+k*4
        y=tl.load(a).to(tl.float32)*x0
        y+=tl.load(a+1).to(tl.float32)*x1
        z23=tl.load(a+2).to(tl.float32)*x2
        z23+=tl.load(a+3).to(tl.float32)*x3
        y+=z23
        y+=tl.load(P+row*4+k).to(tl.float32)*z
        tl.store(Y+base+k*C,y)

def post(s,out,p,r):
    rows,n,c=s.shape
    assert n==4 and c==6144 and s.numel()<2**31
    assert all(x.dtype==torch.bfloat16 and x.is_contiguous() for x in (s,out,p,r))
    y=torch.empty_like(s)
    _post[(rows*(c//512),)](s,out,p,r,y,c,512,num_warps=4,enable_fp_fusion=False)
    return y

@triton.jit
def _norm_part(S,Y,INV,C:tl.constexpr,B:tl.constexpr,SQUARE:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(S+i).to(tl.float32)
    if SQUARE:
        tl.store(Y+i,x*x)
    else:
        tl.store(Y+i,x*tl.load(INV+(tl.program_id(0)//(C//B))))

@triton.jit
def _mix(S,A,Y,C:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)//(C//B)
    col=(tl.program_id(0)%(C//B))*B+tl.arange(0,B)
    s=S+row*(4*C)+col
    a=A+row*4
    y=tl.load(s).to(tl.float32)*tl.load(a).to(tl.float32)
    for k in tl.static_range(1,4):
        y+=tl.load(s+k*C).to(tl.float32)*tl.load(a+k).to(tl.float32)
    tl.store(Y+row*C+col,y)

def norm4(s):
    flat=s.flatten(1)
    c=flat.shape[1]
    assert s.is_contiguous() and c==24576 and s.numel()<2**31 and s.dtype==torch.bfloat16
    y=torch.empty_like(flat,dtype=torch.float32)
    grid=(s.numel()//1024,)
    _norm_part[grid](flat,y,None,c,1024,True)
    inv=torch.rsqrt(y.mean(-1,keepdim=True)+1e-6)
    _norm_part[grid](flat,y,inv,c,1024,False)
    return y

def mix4(s,a):
    rows,_,c=s.shape
    assert a.is_contiguous() and a.shape==(rows,4)
    y=s.new_empty((rows,c))
    _mix[(rows*(c//512),)](s,a,y,c,512,num_warps=4,enable_fp_fusion=False)
    return y

@triton.jit
def _combine(V,P,POS,Y,HEAD,H:tl.constexpr,D:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,D)
    acc=tl.full((D,),0.,tl.float32)
    for k in tl.static_range(8):
        p=tl.load(POS+row*8+k).to(tl.int32)
        acc+=tl.load(V+p*D+col).to(tl.float32)*tl.load(P+p)
    tl.store(Y+(row*H+HEAD)*D+col,acc)

def inverse_rows(order):
    inverse=torch.empty_like(order)
    inverse.scatter_(0,order,torch.arange(order.numel(),device=order.device))
    return inverse

@triton.jit
def _expand_rows(X,INV,Y,STRIDE:tl.constexpr,ROWS:tl.constexpr):
    row=tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    col=tl.arange(0,512)
    x=tl.load(X+row[:,None]*STRIDE+col[None,:])
    for j in tl.static_range(8):
        dst=tl.load(INV+row*8+j).to(tl.int32)
        tl.store(Y+dst[:,None]*512+col[None,:],x)

def expand_rows(x,weights,order,rows):
    assert x.ndim==2 and x.shape[1]==512 and x.stride(1)==1 and x.dtype==torch.bfloat16
    assert len(x)%rows==0 and len(order)==len(x)*8 and len(x)*8*512<2**31
    inverse=inverse_rows(order)
    y=x.new_empty((len(order),512))
    _expand_rows[(len(x)//rows,)](x,inverse,y,x.stride(0),rows,num_warps=4)
    return y,weights.flatten()[order],inverse

def combine(values,weights,order,out,h,inverse=None):
    rows,heads,d=out.shape
    assert values.is_contiguous() and d==512 and out.numel()<2**31
    assert len(order)==rows*8 and values.shape==(rows*8,d)
    # order is a permutation of the original token x rank slots. The inverse
    # gives all eight source positions, sorted to follow expert ID order.
    if inverse is None:inverse=inverse_rows(order)
    positions=inverse.view(rows,8).sort(dim=1).values
    _combine[(rows,)](values,weights,positions,out,h,heads,d,num_warps=4,enable_fp_fusion=False)

@triton.jit
def _pair(G,Y,C:tl.constexpr,B:tl.constexpr):
    p=tl.program_id(0)
    i=p*B+tl.arange(0,B)
    base=i+(p//(C//B))*C
    g=tl.minimum(tl.load(G+base).to(tl.float32),7.)
    u=tl.minimum(tl.maximum(tl.load(G+base+C).to(tl.float32),-7.),7.)
    v=tl.div_rn(tl.full((B,),1.,tl.float32),1.+libdevice.exp(-1.702*g))
    tl.store(Y+i,(g*v)*(u+1.))

def pair(g):
    width=g.shape[1]//2
    y=torch.empty((g.shape[0],width),device=g.device,dtype=g.dtype)
    _pair[(g.shape[0]*(width//1024),)](g,y,width,1024,num_warps=4,enable_fp_fusion=False)
    return y

@triton.jit
def _rms_write(X,INV,W,Y,video,audio,MULTI:tl.constexpr):
    block=tl.program_id(0)
    row=block//6
    pos=block*1024+tl.arange(0,1024)
    if MULTI:
        group=(row>=video).to(tl.int32)+(row>=video+audio).to(tl.int32)
        W=W+group*6144
    x=tl.load(X+pos).to(tl.float32)
    w=tl.load(W+pos%6144)
    tl.store(Y+pos,(x*tl.load(INV+row))*w)

def rms6144(x,w,sizes,eps):
    assert x.is_contiguous() and x.dtype==torch.bfloat16 and x.shape==(len(x),6144)
    assert w.dtype==torch.float32 and w.numel() in (6144,18432) and w.is_contiguous()
    grid=(len(x)*6,)
    sq=torch.empty_like(x,dtype=torch.float32)
    _norm_part[grid](x,sq,None,6144,1024,True)
    inv=torch.rsqrt(sq.mean(-1,keepdim=True)+eps)
    y=torch.empty_like(x)
    _rms_write[grid](x,inv,w,y,*sizes[:2],w.numel()>6144,enable_fp_fusion=False)
    return y
