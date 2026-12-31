"""Unique scores have a unique descending Top-8. Defer ties to the original torch operator."""
import torch,triton
import triton.language as tl
from backend import stream
from expert import _scatter

@triton.jit
def _top8(S,B,Ids,Ties):
    row=tl.program_id(0)
    idx=tl.arange(0,256)
    s=tl.load(S+row*256+idx)+tl.load(B+idx)
    prev=float("inf")
    tied=0
    for j in tl.static_range(8):
        v,i=tl.max(s,0,return_indices=True,return_indices_tie_break_left=False)
        tied=tied|(v==prev).to(tl.int32)
        tl.store(Ids+row*8+j,i)
        s=tl.where(idx==i,-float("inf"),s)
        prev=v
    tied=tied|(tl.max(s,0)==prev).to(tl.int32)
    tl.store(Ties+row,tied)

def select(scores,b):
    assert scores.is_contiguous() and b.is_contiguous() and scores.shape[1]==256
    ids=torch.empty((len(scores),8),device=scores.device,dtype=torch.long)
    ties=torch.empty((len(scores),),device=scores.device,dtype=torch.bool)
    _top8[(len(scores),)](scores,b,ids,ties,num_warps=1)
    idx=torch.nonzero(ties).flatten()
    if idx.numel():
        ids[idx]=(scores.index_select(0,idx)+b).topk(8,dim=-1).indices
    return ids
def heads(moe,options,interrupt,reader,src,out,routing,bias):
    rows,H,d=src.shape
    E,batch=moe.num_experts,options.experts_per_batch
    gate,down=reader.gate,reader.down
    assert d==512 and not gate.rotated and not down.rotated
    for h in range(H):
        interrupt()
        head=src[:,h].contiguous()
        scores=torch.sigmoid(torch.nn.functional.linear(head.float(),routing[h]))
        assert moe.top_k==8
        ids=select(scores,bias[h])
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
