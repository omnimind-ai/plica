"""A BF16 gate and up projection for MAGI's fixed expert geometry."""
import torch as t
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def _project(X,W,Y,M,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pid=tl.program_id(0)
    rm=(pid//(2048//BN))*BM+tl.arange(0,BM)
    rn=(pid%(2048//BN))*BN+tl.arange(0,BN)
    rk=tl.arange(0,BK)
    a=tl.full((BM,BN),0.,tl.float32)
    b=tl.full((BM,BN),0.,tl.float32)
    for k in range(0,512,BK):
        x=tl.load(X+rm[:,None]*512+k+rk[None,:],rm[:,None]<M,0.)
        w=W+rn[:,None]*512+k+rk[None,:]
        gate=tl.load(w)
        up=tl.load(w+2048*512)
        a=tl.dot(x,tl.trans(gate),a)
        b=tl.dot(x,tl.trans(up),b)
    # Preserve the intermediate BF16 rounding of both original matmuls.
    g=tl.minimum(a.to(tl.bfloat16).to(tl.float32),7.)
    u=tl.minimum(tl.maximum(b.to(tl.bfloat16).to(tl.float32),-7.),7.)
    sigmoid=tl.div_rn(tl.full((BM,BN),1.,tl.float32),1.+libdevice.exp(-1.702*g))
    tl.store(Y+rm[:,None]*2048+rn[None,:],(g*sigmoid)*(u+1.),rm[:,None]<M)

configs=((64,64,64,4,3),(128,64,32,4,4),(64,32,64,4,4),(128,64,64,4,2))

def project(x,w,idx):
    assert x.is_contiguous() and w.is_contiguous() and x.dtype==w.dtype==t.bfloat16
    assert x.size(1)==512 and w.shape==(4096,512)
    y=x.new_empty((len(x),2048))
    bm,bn,bk,warps,stages=configs[idx]
    _project[(triton.cdiv(len(x),bm)*(2048//bn),)](x,w,y,len(x),bm,bn,bk,
            num_warps=warps,num_stages=stages,enable_fp_fusion=False)
    return y
