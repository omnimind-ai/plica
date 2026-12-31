"""Fuse the BF16 transformer input RMS norm with the per-modality scale."""
import torch
import triton
import triton.language as tl
from backend import stream
fallback=stream.m.RMSNorm.forward

@triton.jit
def _scaled(X,W,Y,Eps:tl.constexpr):
    r=tl.program_id(0)
    c=tl.arange(0,8192)
    v=tl.load(X+r*6144+c,c<6144,0.).to(tl.float32)
    w=tl.load(W+c,c<6144,0.).to(tl.float32)
    y=v*tl.rsqrt(tl.sum(v*v,axis=0)/6144.+Eps)*w
    tl.store(Y+r*6144+c,y,c<6144)

def fused(self,x,sizes):
    if x.ndim!=2 or x.shape[-1]!=6144 or not x.is_contiguous() or len(x) not in sizes or x.dtype!=torch.bfloat16 or self.out_dtype not in (None,torch.bfloat16):
        return fallback(self,x,sizes)
    weight=self.weight.view(-1,6144)
    w=weight[0 if len(weight)==1 else sizes.index(len(x))]
    out=torch.empty_like(x)
    _scaled[(len(x),)](x,w,out,self.eps,num_warps=8)
    return out
