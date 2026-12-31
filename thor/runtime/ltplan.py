"""Per-shape cuBLASLt plan, strict FP32 accumulators. Device pointers for contiguous row major data."""
import ctypes as c
from functools import lru_cache
from pathlib import Path
import torch
MB=64
P,I=c.c_void_p,c.c_int
@lru_cache(None)
def lib():
    p=Path(__file__).with_name('lt.so')
    dll=c.CDLL(str(p if p.exists() else p.parent/'build'/p.name))
    dll.create.argtypes=[c.POINTER(P),I,I,I,I,I,I]
    dll.info.argtypes=[P,I,c.POINTER(I)]
    dll.destroy.argtypes=[P]
    dll.destroy.restype=None
    dll.run.argtypes=[P,I,P,P,P,P,P]
    return dll
@lru_cache(maxsize=1)
def scratch():return torch.empty(MB*1024**2,device='cuda',dtype=torch.uint8)
class Plan:
    def __init__(self,key):
        self.key=key
        self.ptr=P()
        self.lib=lib()
        self.count=self.lib.create(c.byref(self.ptr),*key,64,MB)
        self.work=scratch()
        self.stream=torch.cuda.current_stream()
        if self.count<0:raise RuntimeError(self.count)
    def info(self,i):
        v=(I*10)()
        assert self.lib.info(self.ptr,i,v)==10
        return list(v)
    def run(self,i,x,w,y):
        assert x.is_contiguous() and w.is_contiguous() and y.is_contiguous()
        assert x.dtype==w.dtype==y.dtype and x.is_cuda and w.is_cuda and y.is_cuda
        assert (len(x),len(w),x.shape[1],int(x.dtype==torch.float32))==self.key and w.shape[1]==x.shape[1] and y.shape==(len(x),len(w))
        assert (x.data_ptr()|w.data_ptr()|y.data_ptr())%256==0
        status=self.lib.run(self.ptr,i,x.data_ptr(),w.data_ptr(),y.data_ptr(),self.work.data_ptr(),self.stream.cuda_stream)
        if status:raise RuntimeError(status)
        return y
    def __del__(self):
        if getattr(self,'ptr',None):self.lib.destroy(self.ptr)
def key(x,w):return (x.shape[0],w.shape[0],x.shape[1],int(x.dtype==torch.float32))
