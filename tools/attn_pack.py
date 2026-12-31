"""Dual MAGI attention. Keep dense flash, FP32 normalization and both BF16 roundings."""
import torch as t
import torch.distributed as dist
import triton
import triton.language as tl
from inference.model import magi2 as magi
from inference.infra import parallel

@triton.jit
def _rotate(X,INV,W,P,R,Y,rows,nv,na,H:tl.constexpr,STRIDE:tl.constexpr,
            MULTI:tl.constexpr,HALF:tl.constexpr,B:tl.constexpr):
    block=tl.program_id(0)
    row=block//(H//B)
    src=tl.load(P+row).to(tl.int32)
    offset=(block%(H//B))*B
    head=offset+tl.arange(0,B)
    d=tl.arange(0,128)
    z=tl.load(INV+src*H+head)
    base=X+src*STRIDE+head[:,None]*128
    if MULTI:
        group=(src>=nv).to(tl.int32)+(src>=nv+na).to(tl.int32)
        W=W+group*128
    a=tl.load(base+d[None,:]).to(tl.float32)*z[:,None]
    a=a*tl.load(W+d)[None,:]
    active=d<2*HALF
    u=tl.where(d<HALF,d+HALF,d-HALF)
    b=tl.load(base+u[None,:]).to(tl.float32)*z[:,None]
    b=b*tl.load(W+u)[None,:]
    j=tl.where(d<HALF,d,d-HALF)
    s=tl.load(R+row*(2*HALF)+j,active,0.).to(tl.float32)
    c=tl.load(R+row*(2*HALF)+j+HALF,active,1.).to(tl.float32)
    ac=a*c[None,:]
    bs=b*s[None,:]
    y=tl.where(d[None,:]<HALF,ac-bs,ac+bs)
    # Write each destination's heads contiguously, ready for the collective.
    dst=(offset//(H//2))*rows*(H//2)+row*(H//2)+head%(H//2)
    tl.store(Y+dst[:,None]*128+d[None,:],tl.where(active[None,:],y,a))

def rotate(x,norm,rope,ctx):
    rows,h,d=x.shape
    assert d==128 and h in (8,64) and x.stride(1)==d and x.stride(2)==1
    assert rope.shape==(rows,96) and rope.is_contiguous() and ctx.inv_perm.is_contiguous()
    assert norm.weight.dtype==t.float32 and norm.num_modality in (1,3)
    inv=t.rsqrt(x.float().pow(2).mean(-1,keepdim=True)+norm.eps)
    assert inv.is_contiguous()
    out=x.new_empty((rows*2,h//2,d))
    _rotate[(rows*h//4,)](x,inv,norm.weight,ctx.inv_perm,rope,out,rows,*ctx.sizes[:2],
                            h,x.stride(0),norm.num_modality>1,48,4,enable_fp_fusion=False)
    return out

def exchange(x):
    y=t.empty_like(x)
    dist.all_to_all_single(y,x)
    return y

@triton.jit
def _scale(X,W,P,Y,rows,valid,WS0,WS1,H:tl.constexpr,GATE:tl.constexpr,B:tl.constexpr):
    b=tl.program_id(0)
    row=b//(H//B)
    head=(b%(H//B))*B+tl.arange(0,B)
    d=tl.arange(0,128)
    if GATE:
        src=tl.load(P+row).to(tl.int32)
        base=(head//(H//2)*rows+src)*(H//2)+head%(H//2)
    else:
        base=row*H+head
    weight=tl.load(W+row*WS0+head*WS1,row<valid,0.)
    a=tl.load(X+base[:,None]*128+d[None,:],row<valid,0.).to(tl.float32)
    tl.store(Y+(row*H+head[:,None])*128+d[None,:],a*weight[:,None])

def scale(x,w,rows,perm=None):
    h=w.size(1)
    assert x.is_contiguous() and x.shape[2]==128 and x.numel()==w.numel()*128
    assert w.dtype==t.float32 and rows>=len(w) and h in (32,64)
    y=x.new_empty((rows,h,128))
    _scale[(rows*h//8,)](x,w,perm,y,rows,len(w),*w.stride(),h,perm is not None,8)
    return y

def sinks(q,k,v,logits,valid):
    out,lse,_=magi.flash_attn_func(q[None,:valid],k[None,:valid],v[None,:valid],
                                  softmax_scale=q.shape[-1]**-0.5,return_attn_probs=True)
    return scale(out[0],t.sigmoid(lse[0].T-logits.float()),len(q))

def forward(self,x,rope,ctx,qk=True,gate=True):
    rows,H,G,D=len(x),self.num_heads_q,self.num_heads_kv,self.head_dim
    assert parallel.world_size()==2 and (H,G,D)==(64,8,128)
    x=self.pre_norm(x,ctx.sizes)
    g=self.linear_g(x.float(),ctx.sizes)
    q,k,v=self.linear_qkv(x,ctx.sizes).split([self.q_size,self.kv_size,self.kv_size],dim=1)
    q,k=q.view(rows,H,D),k.view(rows,G,D)
    if qk:
        q=rotate(q,self.q_norm,rope,ctx)
        k=rotate(k,self.k_norm,rope,ctx)
        q,k=exchange(q),exchange(k)
    else:
        q=magi.apply_rope(self.q_norm(q,ctx.sizes)[ctx.inv_perm],rope)
        k=magi.apply_rope(self.k_norm(k,ctx.sizes)[ctx.inv_perm],rope)
        q,k=parallel.seq_to_head(q),parallel.seq_to_head(k)
    v=parallel.seq_to_head(v.reshape(rows,G,D)[ctx.inv_perm])
    logits=self.sinks.chunk(2)[parallel.rank()]
    if gate:
        out=exchange(sinks(q,k,v,logits,ctx.valid))
        y=scale(out,t.sigmoid(g),rows,ctx.perm).flatten(1)
    else:
        out=parallel.head_to_seq(magi.attention_with_sinks(q,k,v,logits,ctx.valid))
        y=(out[ctx.perm].float()*t.sigmoid(g)[...,None]).flatten(1).bfloat16()
    return self.linear_proj(y,ctx.sizes)
