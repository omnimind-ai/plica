"""Fuse route scaling and FP32 accumulation, one row per program."""
import triton
import triton.language as tl
import torch
from backend import stream

@triton.jit
def _scatter(A,Y,Take,Scale):
    i=tl.program_id(0)
    j=tl.arange(0,512)
    dst=tl.load(Take+i)
    v=tl.load(Y+i*512+j).to(tl.float32)*tl.load(Scale+i)
    tl.atomic_add(A+dst*512+j,v,sem='relaxed')

def heads(moe,options,interrupt,reader,src,out,routing,bias):
    rows,H,d=src.shape
    E,batch=moe.num_experts,options.experts_per_batch
    gate,down=reader.gate,reader.down
    assert d==512 and not gate.rotated and not down.rotated
    for h in range(H):
        interrupt()
        head=src[:,h].contiguous()
        scores=torch.sigmoid(torch.nn.functional.linear(head.float(),routing[h]))
        ids=(scores+bias[h]).topk(moe.top_k,dim=-1).indices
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
            wg=stream.unpack(gate.fmt,gs)
            pair=torch.nn.functional.grouped_mm(head.index_select(0,take),wg.transpose(1,2),offs=offs)
            del wg
            hidden=stream.swiglu7(pair)
            del pair
            wd=stream.unpack(down.fmt,ds)
            y=torch.nn.functional.grouped_mm(hidden,wd.transpose(1,2),offs=offs)
            _scatter[(len(take),)](acc,y,take,weights[start:stop])
            del wd,hidden,y
            events.append(torch.cuda.current_stream().record_event())
        out[:,h].copy_(acc)
    return out.flatten(1)
