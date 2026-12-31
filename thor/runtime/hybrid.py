"""Grouped TMA BF16 down projection plus original per-expert GEMM for short matrices."""
import tiles,torch,groupheads
from unittest.mock import patch
from functools import partial,lru_cache
mm=torch.mm
@lru_cache(maxsize=8)
def op(slug):return tiles.Gate(slug,2,2)
def down(x,w,offs,bounds,*,cut=256,slug='dc256k64c21s2tma',raster=2,swizzle=2,guard=False):
    gate=op(slug)
    n=len(x)
    assert w.shape==(len(offs),512,2048) and x.shape==(n,2048) and len(bounds)==len(w)+1
    assert all(z.is_cuda and z.is_contiguous() for z in (x,w,offs)) and x.dtype==w.dtype==torch.bfloat16
    assert offs.dtype==torch.int32 and bounds[-1]-bounds[0]==n and 1<=len(offs)<=64
    if guard:
        tmp=x.new_full((n+256,512),float('nan'))
        y=tmp[128:-128]
    else:y=x.new_empty((n,512))
    rc=gate.lib.run(*[p.data_ptr() for p in (x,w,y,offs,gate.buf)],512,2048,len(offs),gate.sms,raster,swizzle+((cut<<8) if slug.startswith('split') else 0),torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(rc)
    start=bounds[0]
    if cut:
        for i,(a,b) in enumerate(zip(bounds,bounds[1:])):
            if 0<b-a<=cut:
                mm(x[a-start:b-start],w[i].T,out=y[a-start:b-start])
    if guard:assert torch.isnan(tmp[:128]).all() and torch.isnan(tmp[-128:]).all() and torch.isfinite(y).all()
    return y
def configure(stack,a,**kwargs):
    stack.enter_context(patch.object(groupheads,'lower',partial(down,**kwargs)))
    return a
