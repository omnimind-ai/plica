"""Read-only bridge to a pinned upstream, with PyTorch Flash returning logsumexp."""
from pathlib import Path
import os, sys, importlib.util, types, time, json, gc
import torch as t
from safetensors import safe_open
ROOT=Path(__file__).resolve().parent
W=Path(os.environ.get('PLICA_WEIGHTS', ROOT/'weights')).expanduser().resolve()
UPSTREAM=Path(os.environ.get('PLICA_UPSTREAM', ROOT/'upstream')).expanduser().resolve()
sys.path.insert(0,str(UPSTREAM))

def flash(q,k,v,softmax_scale=None,return_attn_probs=False):
    out,lse,*_=t.ops.aten._scaled_dot_product_flash_attention.default(
        q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),0.,False,scale=softmax_scale)
    result=out.transpose(1,2)
    return (result,lse,None) if return_attn_probs else result

# This adapter covers the two noncausal call forms in the pinned release.
mod=types.ModuleType('flash_attn')
mod.__spec__=importlib.util.spec_from_loader('flash_attn',loader=None)
mod.flash_attn_func=flash
sys.modules['flash_attn']=mod
from inference.common.magi2_config import load_config
from inference.model.magi2 import Magi2Transformer
from inference.pipeline.data_proxy import Sequence, References
C=load_config(str(UPSTREAM/'configs/magi2.json'))
INDEX=json.loads((W/'base/model.safetensors.index.json').read_text())['weight_map']
CG=Path('/sys/fs/cgroup')/Path(Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/'))
def emit(phase,**kw):
    data=dict(phase=phase,**kw)
    for k in ('memory.current','memory.peak','memory.swap.current'):
        if (CG/k).exists(): data[k]=int((CG/k).read_text())
    data.update({k:int(v.split()[0]) for k,v in
        (r.split(':') for r in Path('/proc/meminfo').read_text().splitlines())
        if k in ('MemAvailable','SwapFree')})
    data.update(alloc=t.cuda.memory_allocated(),reserved=t.cuda.memory_reserved(),
                peak=t.cuda.max_memory_allocated(),peak_reserved=t.cuda.max_memory_reserved())
    with open('results.jsonl','a') as fp: print(json.dumps(data),file=fp)
    print(phase,kw,flush=True)

def run(phase,fn):
    t.cuda.synchronize()
    t.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    y=fn()
    t.cuda.synchronize()
    sec=time.perf_counter()-start
    fields={}
    if isinstance(y,t.Tensor):
        fields=dict(shape=list(y.shape),dtype=str(y.dtype),finite=bool(t.isfinite(y).all()))
    emit(phase,seconds=sec,**fields)
    if fields and not fields['finite']: raise ValueError(phase)
    return y

def empty():
    gc.collect()
    t.cuda.empty_cache()

def make_model():
    with t.device('meta'):
        model=Magi2Transformer(C.arch_config)
    model.pre_adapter.rope.to_empty(device='cuda')
    model.reset_buffers()
    return model.eval().requires_grad_(False)

def load_section(model,key):
    module=model.get_submodule(key)
    # Do not read extra shards or materialize unrequested layers.
    items=module.state_dict()
    paths={INDEX[key+'.'+name] for name in items}
    assert len(paths)==1
    with safe_open(W/'base'/paths.pop(),framework='pt',device='cpu') as reader:
        weights={}
        for name,ref in items.items():
            v=reader.get_tensor(key+'.'+name)
            if v.shape!=ref.shape or v.dtype!=ref.dtype: raise ValueError(name)
            weights[name]=v.to('cuda')
        module.load_state_dict(weights,assign=True,strict=True)
    return module
