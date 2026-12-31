from pathlib import Path
"""CUTLASS fused gated output with exact gate/up ordering for a 128-wide CTA."""
import ctypes as c
import torch,triton
import triton.language as tl
from backend.unpack import _e2m1,_e4m3
from backend import stream
from expert import _scatter
@triton.jit
def _decode(Q,S,G,Y,B:tl.constexpr):
    idx=tl.program_id(0)*B+tl.arange(0,B)

    r=idx//256
    v=tl.load(Q+idx).to(tl.int32)
    j=idx%256//8
    offset=(r//128)*4096+(j//4)*512+r%32*16+(r//32%4)*4+j%4
    scale=_e4m3(tl.load(S+offset))*tl.load(G+r//4096)
    y=tl.interleave((_e2m1(v>>4)*scale).to(tl.bfloat16),(_e2m1(v&15)*scale).to(tl.bfloat16))
    row=tl.program_id(0)*(B//256)
    dst=row//4096*4096+(row%2048//64)*128+(row//2048%2)*64+row%64
    tl.store(Y+dst*512+tl.arange(0,B*2),y)
def decode(data):
    q,s,g=data
    assert q.shape[1:]==(4096,256) and q.is_contiguous() and s.is_contiguous() and g.is_contiguous()
    w=torch.empty((len(q),4096,512),device=q.device,dtype=torch.bfloat16)
    _decode[(q.numel()//1024,)](q,s.view(torch.uint8),g,w,1024,num_warps=4)
    return w
class Gate:
    def __init__(self):
        self.lib=c.CDLL(str(Path(__file__).with_name('cglud.so')))
        self.lib.run.argtypes=[c.c_void_p]*5+[c.c_int]*4+[c.c_void_p]
        self.buf=torch.empty(16*1024**2,device='cuda',dtype=torch.uint8)
        self.sms=torch.cuda.get_device_properties(0).multi_processor_count
    def __call__(self,x,w,ends,guard=False):
        assert x.shape[1]==512 and x.is_contiguous() and x.dtype==torch.bfloat16
        assert w.shape==(len(ends),4096,512) and w.is_contiguous()
        assert ends.dtype==torch.int32 and ends.is_contiguous()
        if guard:
            y=x.new_full((len(x)*2,2048),float('nan'))
        else:
            y=x.new_empty((len(x),2048))
        status=self.lib.run(*[v.data_ptr() for v in (x,w,y,ends,self.buf)],4096,512,len(ends),self.sms,torch.cuda.current_stream().cuda_stream)
        if status:raise RuntimeError(status)
        if guard:assert torch.isnan(y[len(x):]).all() and torch.isfinite(y[:len(x)]).all()
        return y[:len(x)]

import top8
from functools import lru_cache
@lru_cache(maxsize=1)
def cached_gate():
    return Gate()

def heads(moe,options,interrupt,reader,src,out,routing,bias):
    gemm=cached_gate()
    rows,H,d=src.shape
    E,batch=moe.num_experts,options.experts_per_batch
    gate,down=reader.gate,reader.down
    assert d==512 and not gate.rotated and not down.rotated
    for h in range(H):
        interrupt()
        head=src[:,h].contiguous()
        scores=torch.sigmoid(torch.nn.functional.linear(head.float(),routing[h]))
        assert moe.top_k==8
        ids=top8.select(scores,bias[h])
        weights=torch.nn.functional.normalize(scores.gather(1,ids),p=1,dim=-1,eps=1e-12)*moe.route_scale
        flat=ids.flatten()
        order=flat.argsort(stable=True)
        ends=torch.searchsorted(flat[order],torch.arange(1,E+1,device=src.device)).int()
        tokens,weights=order//moe.top_k,weights.flatten()[order]
        acc=torch.zeros(rows,d,device=src.device,dtype=torch.float32)
        bounds=[0]+ends.tolist()
        spans=[(h*E+i,h*E+min(i+batch,E)) for i in range(0,E,batch) if bounds[i]!=bounds[min(i+batch,E)]]
        events=[]
        for (lo,hi),(gs,ds) in zip(spans,reader.batches(spans)):
            a,b=lo-h*E,hi-h*E
            start,stop=bounds[a],bounds[b]
            take=tokens[start:stop]
            if len(events)>=2: events.pop(0).synchronize()
            offs=ends[a:b]-start
            wg=decode(gs)
            hidden=gemm(head.index_select(0,take),wg,offs)
            del wg
            wd=stream.unpack(down.fmt,ds)
            y=torch.nn.functional.grouped_mm(hidden,wd.transpose(1,2),offs=offs)
            _scatter[(len(take),)](acc,y,take,weights[start:stop])
            del wd,hidden,y
            events.append(torch.cuda.current_stream().record_event())
        out[:,h].copy_(acc)
    return out.flatten(1)
