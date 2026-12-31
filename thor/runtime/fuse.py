import triton
import triton.language as tl
import torch
from backend import stream

@triton.jit
def _normrope(X,Pos,R,W,O,H:tl.constexpr,Offset:tl.constexpr,Half:tl.constexpr):
    i=tl.program_id(0)
    row=i//H
    h=i%H
    p=tl.load(Pos+row)
    c=tl.arange(0,128)
    base=X+row*10240+Offset+h*128
    x=tl.load(base+c).to(tl.float32)
    inv=tl.rsqrt(tl.sum(x*x,0)/128.+1e-6)
    other=tl.where(c<Half,c+Half,c-Half)
    y=tl.load(base+other).to(tl.float32)
    x=x*inv*tl.load(W+c)
    y=y*inv*tl.load(W+other)
    sin=tl.load(R+p*(2*Half)+c%Half)
    cos=tl.load(R+p*(2*Half)+Half+c%Half)
    z=tl.where(c<Half,x*cos-y*sin,x*cos+y*sin)
    tl.store(O+(p*H+h)*128+c,tl.where(c<2*Half,z,x))

@triton.jit
def _gate(Y,Mass,G,Pos,O,S:tl.constexpr,T:tl.constexpr):
    i=tl.program_id(0)
    row=i//64
    h=i%64
    p=tl.load(Pos+row)
    c=tl.arange(0,128)
    y=tl.load(Y+p*S+h*T+c).to(tl.float32)
    v=(y*tl.load(Mass+p*64+h)).to(tl.bfloat16).to(tl.float32)
    tl.store(O+i*128+c,v*tl.load(G+i))

def attn(a,x,rope,ctx,options):
    n=len(x)
    assert ctx.valid==n and rope.is_contiguous() and rope.shape[-1]==96
    q=x.new_empty(n,64,128)
    k=x.new_empty(n,8,128)
    v=torch.empty_like(k)
    gates=x.new_empty((n,64),dtype=torch.float32)
    active=-1
    for sl,kind,sizes in stream.chunks(ctx.sizes,options.token_chunk):
        idx=kind if a.linear_qkv.num_modality>1 else 0
        if idx!=active:
            w=a.linear_qkv.weight_for(idx,x.device)
            active=idx
        rows=a.pre_norm(x[sl],sizes)
        gates[sl].copy_(a.linear_g(rows.float(),sizes).sigmoid_())
        assert not a.linear_qkv.matrix.rotated
        raw=torch.nn.functional.linear(rows,w)
        pos=ctx.perm[sl]
        assert pos.is_contiguous()
        for h,start,norm,out in [(64,0,a.q_norm,q),(8,8192,a.k_norm,k)]:
            weight=norm.weight.view(-1,128)[idx]
            _normrope[(len(raw)*h,)](raw,pos,rope,weight,out,h,start,48,num_warps=1)
        v[pos]=raw[:,9216:].view(-1,8,128)
    y,lse=torch.ops.aten._scaled_dot_product_cudnn_attention(*[z.transpose(0,1).unsqueeze(0) for z in (q,k,v)],None,True)[:2]
    mass=torch.sigmoid(lse.reshape(64,n).T-a.sinks).contiguous()
    assert y.stride(-1)==1
    _gate[(n*64,)](y,mass,gates,ctx.perm,q,y.stride(2),y.stride(1),num_warps=1)
    assert not a.linear_proj.matrix.rotated
    active=-1
    for sl,kind,_ in stream.chunks(ctx.sizes,options.token_chunk):
        idx=kind if a.linear_proj.num_modality>1 else 0
        if idx!=active:
            w=a.linear_proj.weight_for(idx,x.device)
            active=idx
        torch.mm(q[sl].flatten(1),w.T,out=x[sl])
    return x
