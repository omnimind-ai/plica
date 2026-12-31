"""Match PyTorch's reduction order and round-to-nearest division in all 20 Sinkhorn iterations."""
import torch,triton
import triton.language as tl
import inplace
from backend import stream
from unittest.mock import patch
@triton.jit
def _sum(a,b,c,d,Mode:tl.constexpr):
    if Mode==0:return ((a+b)+c)+d
    if Mode==1:return (a+b)+(c+d)
    if Mode==2:return (a+c)+(b+d)
    if Mode==3:return (a+d)+(b+c)
    if Mode==4:return ((a+c)+b)+d
    return ((a+d)+c)+b
@triton.jit
def _line(a,b,c,d,Eps:tl.constexpr,Mode:tl.constexpr):
    scale=_sum(a,b,c,d,Mode)+Eps
    return tl.div_rn(a,scale),tl.div_rn(b,scale),tl.div_rn(c,scale),tl.div_rn(d,scale)
@triton.jit
def _sink(X,Y,Rows,Eps:tl.constexpr,Steps:tl.constexpr,Col:tl.constexpr,Row:tl.constexpr,BS:tl.constexpr):
    rows=tl.program_id(0)*BS+tl.arange(0,BS)
    base=rows*16
    ok=rows<Rows
    v0=tl.load(X+base+0,ok,1.)
    v1=tl.load(X+base+1,ok,1.)
    v2=tl.load(X+base+2,ok,1.)
    v3=tl.load(X+base+3,ok,1.)
    v4=tl.load(X+base+4,ok,1.)
    v5=tl.load(X+base+5,ok,1.)
    v6=tl.load(X+base+6,ok,1.)
    v7=tl.load(X+base+7,ok,1.)
    v8=tl.load(X+base+8,ok,1.)
    v9=tl.load(X+base+9,ok,1.)
    v10=tl.load(X+base+10,ok,1.)
    v11=tl.load(X+base+11,ok,1.)
    v12=tl.load(X+base+12,ok,1.)
    v13=tl.load(X+base+13,ok,1.)
    v14=tl.load(X+base+14,ok,1.)
    v15=tl.load(X+base+15,ok,1.)
    for _ in range(Steps):
        v0,v4,v8,v12=_line(v0,v4,v8,v12,Eps,Col)
        v1,v5,v9,v13=_line(v1,v5,v9,v13,Eps,Col)
        v2,v6,v10,v14=_line(v2,v6,v10,v14,Eps,Col)
        v3,v7,v11,v15=_line(v3,v7,v11,v15,Eps,Col)
        v0,v1,v2,v3=_line(v0,v1,v2,v3,Eps,Row)
        v4,v5,v6,v7=_line(v4,v5,v6,v7,Eps,Row)
        v8,v9,v10,v11=_line(v8,v9,v10,v11,Eps,Row)
        v12,v13,v14,v15=_line(v12,v13,v14,v15,Eps,Row)
    tl.store(Y+base+0,v0,ok)
    tl.store(Y+base+1,v1,ok)
    tl.store(Y+base+2,v2,ok)
    tl.store(Y+base+3,v3,ok)
    tl.store(Y+base+4,v4,ok)
    tl.store(Y+base+5,v5,ok)
    tl.store(Y+base+6,v6,ok)
    tl.store(Y+base+7,v7,ok)
    tl.store(Y+base+8,v8,ok)
    tl.store(Y+base+9,v9,ok)
    tl.store(Y+base+10,v10,ok)
    tl.store(Y+base+11,v11,ok)
    tl.store(Y+base+12,v12,ok)
    tl.store(Y+base+13,v13,ok)
    tl.store(Y+base+14,v14,ok)
    tl.store(Y+base+15,v15,ok)
def solve(m,out,eps=1e-12,iters=20,col=0,row=2,bs=64):
    assert m.is_contiguous() and out.is_contiguous() and m.shape[1:]==(4,4) and out.shape==m.shape
    _sink[(triton.cdiv(len(m),bs),)](m,out,len(m),eps,iters,col,row,bs,num_warps=bs//32)
    return out
def tail(self,s,h):
    rows,n,c=s.shape
    gate,post,res=h.split([n,n,n*n],dim=-1)
    m=torch.softmax(res.view(rows,n,n),dim=-1)+self.EPS
    out=solve(m,torch.empty_like(m,dtype=s.dtype),self.EPS,self.SINKHORN_ITERS)
    mixed=s.new_empty(rows,c)
    inplace._mix[(rows,c//512)](s,torch.sigmoid(gate).to(s.dtype).contiguous(),mixed,c,512)
    return (2*torch.sigmoid(post)).to(s.dtype),out,mixed
def pre(self,s,ctx):
    rows,n,c=s.shape
    assert n==4 and c==6144 and s.is_contiguous()
    x=torch.empty((rows,n*c),device=s.device,dtype=torch.float32)
    inplace._norm[(rows,)](s,x,n*c,32768,num_warps=8)
    h=self.proj(x,ctx.sizes)+self.bias
    return tail(self,s,h)
def configure(stack,a):
    stack.enter_context(patch.object(stream.m.HyperConnection,'pre',pre))
    return a
