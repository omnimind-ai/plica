"""Pack the same 16 FP32 router operands and BF16 gather sources in one pass."""
from unittest.mock import patch
import groupheads,torch,triton,triton.language as tl
@triton.jit
def transpose(S,B,F,Rows:tl.constexpr):
    i=tl.program_id(0)
    c=tl.arange(0,512)
    j=i%16*Rows+i//16
    x=tl.load(S+i*512+c)
    tl.store(B+j*512+c,x)
    tl.store(F+j*512+c,x.to(tl.float32))
def pack(src):
    r,h,d=src.shape
    assert (h,d)==(16,512) and src.is_contiguous() and src.dtype==torch.bfloat16
    b=src.new_empty((h,r,d))
    f=src.new_empty((h,r,d),dtype=torch.float32)
    transpose[(r*h,)](src,b,f,r,num_warps=2)
    return b,f
def configure(stack,a):
    stack.enter_context(patch.object(groupheads,'pack_heads',pack))
    return a
