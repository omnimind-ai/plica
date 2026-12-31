import ctypes as c
from functools import lru_cache,partial
import torch,fastglu
from backend import stream
from pathlib import Path
from unittest.mock import patch
@lru_cache(maxsize=1)
def kernel():
    p=Path(__file__).resolve().parent/'unaligned.so'
    lib=c.CDLL(str(p if p.exists() else p.with_name('build')/p.name))
    lib.run.argtypes=[c.c_void_p]*4+[c.c_int]*4+[c.c_void_p]
    return lib
def unpack(data,gate,threads,variant):
    q,s,g=data
    n,k=(4096,512) if gate else (512,2048)
    assert q.shape[1:]==(n,k//2) and q.dtype==torch.uint8 and s.dtype==torch.float8_e4m3fn and g.dtype==torch.float32
    assert s.numel()==q.numel()//8 and g.numel()==len(q) and all(a.is_contiguous() and a.is_cuda for a in data)
    out=q.new_empty((len(q),n,k),dtype=torch.bfloat16)
    status=kernel().run(*[t.data_ptr() for t in (q,s,g,out)],int(gate),len(q),threads,variant,torch.cuda.current_stream().cuda_stream)
    if status:raise RuntimeError(status)
    return out
origin=stream.unpack
def down(fmt,data,threads,variant):
    if fmt=='nvfp4' and data[0].shape[1:]==(512,1024):return unpack(data,False,threads,variant)
    return origin(fmt,data)
def configure(stack,a,gate=(256,3),lower=(256,3)):
    if gate:stack.enter_context(patch.object(fastglu,'decode',partial(unpack,gate=True,threads=gate[0],variant=gate[1])))
    if lower:stack.enter_context(patch.object(stream,'unpack',partial(down,threads=lower[0],variant=lower[1])))
    return a
