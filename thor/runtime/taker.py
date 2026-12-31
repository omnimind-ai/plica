import ctypes as c,torch
from pathlib import Path
from functools import lru_cache
from unittest.mock import patch
P,I=c.c_void_p,c.c_int
@lru_cache(maxsize=1)
def library():
    f=Path(__file__).with_name('take.so')
    lib=c.CDLL(str(f if f.exists() else f.parent/'build'/f.name))
    lib.run.argtypes=[P,P,P,I,I,I,P]
    return lib
def gather(x,ids,v,t,guard=False):
    assert x.shape[1:]==(512,) and x.dtype==torch.bfloat16 and x.is_contiguous()
    assert ids.dtype==torch.int64 and ids.is_contiguous() and ids.ndim==1 and x.device==ids.device
    if guard:
        raw=x.new_full((len(ids)+2,512),float('nan'))
        y=raw[1:-1]
    else:y=x.new_empty((len(ids),512))
    rc=library().run(x.data_ptr(),ids.data_ptr(),y.data_ptr(),len(ids),v,t,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(rc)
    if guard:assert raw[0].isnan().all() and raw[-1].isnan().all()
    return y
def configure(stack,a):
    from functools import partial
    import groupheads
    stack.enter_context(patch.object(groupheads,'take_rows',partial(gather,v=2,t=128)))
    return a
