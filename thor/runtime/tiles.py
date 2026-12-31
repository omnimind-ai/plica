"""Isolated CUTLASS grouped gate choices for real expert or single-group dense weights."""
import torch,triton,ctypes as c
import triton.language as tl
import fastglu
from pathlib import Path
from functools import lru_cache
from backend.unpack import _e2m1,_e4m3
P,I=c.c_void_p,c.c_int
original=fastglu.cached_gate
@triton.jit
def _unpack(Q,S,G,Y,B:tl.constexpr,K:tl.constexpr,N:tl.constexpr,Half:tl.constexpr,Rows:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    r=i//(K//2)
    v=tl.load(Q+i).to(tl.int32)
    j=i%(K//2)//8
    off=(r//128)*(K*8)+(j//4)*512+(r%32)*16+(r//32%4)*4+j%4
    scale=_e4m3(tl.load(S+off))*tl.load(G+r//Rows)
    y=tl.interleave((_e2m1(v>>4)*scale).to(tl.bfloat16),(_e2m1(v&15)*scale).to(tl.bfloat16))
    row=tl.program_id(0)*B//(K//2)
    dst=row//N*N+(row%(N//2)//Half)*(2*Half)+(row//(N//2)%2)*Half+row%Half
    tl.store(Y+dst*K+tl.program_id(0)*B*2%K+tl.arange(0,B*2),y)
def decode(data,n=4096,k=512,tile=128):
    q,s,g=data
    assert all(x.is_cuda and x.is_contiguous() for x in data)
    assert q.dtype==torch.uint8 and s.dtype==torch.float8_e4m3fn and g.dtype==torch.float32 and q.shape[-1]==k//2
    assert q.numel()==s.numel()*8 and q.numel()%(k*n//2)==0
    y=q.new_empty((q.numel()*2//(k*n),n,k),dtype=torch.bfloat16)
    b=1024
    assert (k==512 and tile%8==0) or k//2%b==0
    _unpack[(q.numel()//b,)](q,s.view(torch.uint8),g,y,b,k,n,tile//2,q.numel()*2//k//g.numel(),num_warps=4)
    return y
@lru_cache(None)
def library(name):
    f=Path(__file__).with_name(name+'.so')
    dll=c.CDLL(str(f if f.exists() else f.parent/'build'/f.name))
    dll.run.argtypes=[P]*5+[I]*6+[P]
    return dll
class Gate:
    def __init__(self,name,raster=0,swizzle=1):
        self.lib=library(name)
        self.buf=original().buf
        self.sms=torch.cuda.get_device_properties(0).multi_processor_count
        self.raster=raster
        self.swizzle=swizzle
    def __call__(self,x,w,ends,guard=False):
        groups,n,k=w.shape
        assert x.shape[1]==k and x.dtype==w.dtype==torch.bfloat16 and ends.dtype==torch.int32
        assert 1<=groups==len(ends)<=64 and all(t.is_cuda and t.is_contiguous() for t in (x,w,ends))
        tmp=x.new_full((len(x)+256,n//2),float('nan')) if guard else None
        y=tmp[128:-128] if guard else x.new_empty((len(x),n//2))
        rc=self.lib.run(*[v.data_ptr() for v in (x,w,y,ends,self.buf)],n,k,groups,self.sms,self.raster,self.swizzle,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(rc)
        if guard:assert torch.isnan(tmp[:128]).all() and torch.isnan(tmp[-128:]).all() and torch.isfinite(y).all()
        return y
