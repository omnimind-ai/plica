import json,torch,ltplan
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import torch.nn.functional as F
configs={tuple(v['shape']):v['config'] for v in json.loads(Path(__file__).with_name('projection.json').read_text())}
calls=Counter()
orig_mm=torch.mm
orig_linear=F.linear
@lru_cache(maxsize=64)
def get_plan(key):
    if key not in configs:return None
    plan=ltplan.Plan(key)
    for i in range(plan.count):
        if plan.info(i)==configs[key]:return plan,i
    raise RuntimeError(f'unknown cuBLASLt algorithm for {key}')
def project(x,w,out):
    if x.dtype!=torch.bfloat16 or x.ndim!=2 or w.ndim!=2 or x.device.type!='cuda' or not w.is_contiguous() or not x.is_contiguous():return
    key=ltplan.key(x,w)
    item=get_plan(key)
    if item is None:return
    plan,i=item
    if torch.cuda.current_stream()!=plan.stream:return
    if out is None:out=x.new_empty((len(x),len(w)))
    if not out.is_contiguous() or (x.data_ptr()|w.data_ptr()|out.data_ptr())%256!=0:return
    calls[str(key)]+=1
    return plan.run(i,x,w,out)
def linear(x,w,bias=None):
    y=project(x,w,None) if bias is None else None
    return orig_linear(x,w,bias) if y is None else y
def mm(x,w,*,out=None):
    y=project(x,w.T,out)
    return orig_mm(x,w,out=out) if y is None else y
def configure(stack,a):
    stack.enter_context(patch.object(torch,'mm',mm))
    stack.enter_context(patch.object(F,'linear',linear))
    return a
