"""A direct CUDA launch on the caller's PyTorch stream."""
import ctypes as ct
from runtime import ROOT,t

lib=ct.CDLL(str(ROOT/'libnorm_rows.so'))
lib.norm4.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p]
lib.norm4.restype=ct.c_int

def launch(x,y,inv,threads=512):
    assert x.is_cuda and x.is_contiguous() and x.data_ptr()%8==0
    assert x.numel()==len(x)*24576 and x.dtype==t.bfloat16
    if y is not None:
        assert y.is_contiguous() and y.shape==(len(x),24576) and y.dtype==t.float32
    if inv is not None:
        assert inv.is_contiguous() and inv.shape==(len(x),1) and inv.dtype==t.float32
    code=lib.norm4(x.data_ptr(),None if y is None else y.data_ptr(),
                   None if inv is None else inv.data_ptr(),len(x),threads,t.cuda.current_stream().cuda_stream)
    if code:raise RuntimeError(('norm4',code))

def apply(x):
    y=x.new_empty((len(x),24576),dtype=t.float32)
    launch(x,y,None)
    return y
