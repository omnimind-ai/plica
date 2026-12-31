"""Fused four-stream residuals for the MAGI-2 6144-wide hidden state."""
import torch
import triton
import triton.language as tl

@triton.jit
def _mix(S, Gate, Out, Width: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)*Block + tl.arange(0,Block)
    y = tl.full((Block,),0.,tl.float32)
    for i in tl.static_range(4):
        x = tl.load(S+(row*4+i)*Width+col).to(tl.float32)
        y += x*tl.load(Gate+row*4+i).to(tl.float32)
    tl.store(Out+row*Width+col,y)

@triton.jit
def _residual(S, Branch, Post, Res, Out, Width: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)*Block + tl.arange(0,Block)
    base = row*4*Width+col
    s0 = tl.load(S+base).to(tl.float32)
    s1 = tl.load(S+base+Width).to(tl.float32)
    s2 = tl.load(S+base+2*Width).to(tl.float32)
    s3 = tl.load(S+base+3*Width).to(tl.float32)
    branch = tl.load(Branch+row*Width+col).to(tl.float32)
    for i in tl.static_range(4):
        coeff = Res+row*16+4*i
        t = tl.load(coeff).to(tl.float32)*s0 + tl.load(coeff+1).to(tl.float32)*s1
        t += tl.load(coeff+2).to(tl.float32)*s2
        t += tl.load(coeff+3).to(tl.float32)*s3
        t += tl.load(Post+row*4+i).to(tl.float32)*branch
        tl.store(Out+base+i*Width,t)

@triton.jit
def _norm(S,Out,Width:tl.constexpr,Block:tl.constexpr):
    row = tl.program_id(0)
    idx = tl.arange(0,Block)
    x = tl.load(S+row*Width+idx,idx<Width,other=0.).to(tl.float32)
    y = x*tl.rsqrt(tl.sum(x*x,axis=0)/Width+1e-6)
    tl.store(Out+row*Width+idx,y,idx<Width)

def pre(self,s,ctx):
    rows,n,c = s.shape
    assert n==4 and c==6144 and s.is_contiguous()
    x=torch.empty((rows,n*c),device=s.device,dtype=torch.float32)
    _norm[(rows,)](s,x,n*c,32768,num_warps=8)
    h=self.proj(x,ctx.sizes)+self.bias
    gate,post,res=h.split([n,n,n*n],dim=-1)
    m=torch.softmax(res.view(rows,n,n),dim=-1)+self.EPS
    for _ in range(self.SINKHORN_ITERS):
        m=m/(m.sum(dim=-2,keepdim=True)+self.EPS)
        m=m/(m.sum(dim=-1,keepdim=True)+self.EPS)
    mixed=s.new_empty(rows,c)
    _mix[(rows,c//512)](s,torch.sigmoid(gate).to(s.dtype).contiguous(),mixed,c,512)
    return (2*torch.sigmoid(post)).to(s.dtype),m.to(s.dtype),mixed

def post(s,out,h_post,h_res):
    rows,n,c=s.shape
    assert n==4 and c==6144 and all(t.is_contiguous() for t in (s,out,h_post,h_res))
    result=s
    _residual[(rows,c//512)](s,out,h_post,h_res,result,c,512)
    return result
