"""Combine QKV postprocessing in one grid and emit both gate and QKV inputs from pre-norm."""
import torch,triton
import triton.language as tl
import fuse
from backend import stream
from unittest.mock import patch
@triton.jit
def _dual(X,W,Y,Z,Eps:tl.constexpr):
    r=tl.program_id(0)
    c=tl.arange(0,8192)
    v=tl.load(X+r*6144+c,c<6144,0.).to(tl.float32)
    w=tl.load(W+c,c<6144,0.).to(tl.float32)
    y=(v*tl.rsqrt(tl.sum(v*v,axis=0)/6144.+Eps)*w).to(tl.bfloat16)
    tl.store(Y+r*6144+c,y,c<6144)
    tl.store(Z+r*6144+c,y.to(tl.float32),c<6144)
@triton.jit
def _pack(X,Pos,R,Wq,Wk,Q,K,V):
    i=tl.program_id(0)
    row=i//80
    h=i%80
    p=tl.load(Pos+row)
    c=tl.arange(0,128)
    base=X+row*10240+h*128
    if h>=72:
        tl.store(V+(p*8+h-72)*128+c,tl.load(base+c))
    else:
        w=tl.where(h<64,Wq,Wk)
        x=tl.load(base+c).to(tl.float32)
        inv=tl.rsqrt(tl.sum(x*x,0)/128.+1e-6)
        other=tl.where(c<48,c+48,c-48)
        y=tl.load(base+other).to(tl.float32)
        x=x*inv*tl.load(w+c)
        y=y*inv*tl.load(w+other)
        sin=tl.load(R+p*96+c%48)
        cos=tl.load(R+p*96+48+c%48)
        z=tl.where(c<48,x*cos-y*sin,x*cos+y*sin)
        val=tl.where(c<96,z,x)
        if h<64:
            tl.store(Q+(p*64+h)*128+c,val)
        else:
            tl.store(K+(p*8+h-64)*128+c,val)
def attn(a,x,rope,ctx,options,normalized=False,out_chunk=None):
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
        if normalized:
            rows=x[sl]
            fp=rows.float()
        else:
            rows=torch.empty_like(x[sl])
            fp=torch.empty_like(rows,dtype=torch.float32)
            scale=a.pre_norm.weight.view(-1,6144)[idx]
            _dual[(len(rows),)](x[sl],scale,rows,fp,a.pre_norm.eps,num_warps=8)
        gates[sl].copy_(a.linear_g(fp,sizes).sigmoid_())
        del fp
        assert not a.linear_qkv.matrix.rotated
        raw=torch.nn.functional.linear(rows,w)
        pos=ctx.perm[sl]
        qw,kw=(norm.weight.view(-1,128)[idx] for norm in (a.q_norm,a.k_norm))
        _pack[(len(raw)*80,)](raw,pos,rope,qw,kw,q,k,v,num_warps=1)
        del raw,rows
    y,lse=torch.ops.aten._scaled_dot_product_cudnn_attention(*[z.transpose(0,1).unsqueeze(0) for z in (q,k,v)],None,True)[:2]
    mass=torch.sigmoid(lse.reshape(64,n).T-a.sinks).contiguous()
    assert y.stride(-1)==1
    fuse._gate[(n*64,)](y,mass,gates,ctx.perm,q,y.stride(2),y.stride(1),num_warps=1)
    assert not a.linear_proj.matrix.rotated
    active=-1
    for sl,kind,_ in stream.chunks(ctx.sizes,out_chunk or options.token_chunk):
        idx=kind if a.linear_proj.num_modality>1 else 0
        if idx!=active:
            w=a.linear_proj.weight_for(idx,x.device)
            active=idx
        torch.mm(q[sl].flatten(1),w.T,out=x[sl])
    return x
def configure(stack,a):
    stack.enter_context(patch.object(stream,'_attention',attn))
    return a
