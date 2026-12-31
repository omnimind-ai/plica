"""Route heads together. Keep the ordered FP32 accumulation from the frozen version."""
import torch,triton,triton.language as tl
import stable,fastglu
from backend import stream
from functools import partial
@triton.jit
def _select(S,B,Ids,Ties,Rows:tl.constexpr):
    row=tl.program_id(0)
    idx=tl.arange(0,256)
    s=tl.load(S+row*256+idx)+tl.load(B+(row//Rows)*256+idx)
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
def pack_heads(src):return src.transpose(0,1).contiguous(),None
def argsort(flat):return flat.argsort(dim=1,stable=True)
def route(src,routing,bias,moe,batched):
    rows,H,d=src.shape
    hh,fp=pack_heads(src)
    if batched:
        scores=torch.bmm(hh.float(),routing.transpose(1,2)).sigmoid_()
    else:
        scores=torch.empty(H,rows,256,device=src.device,dtype=torch.float32)
        for i in range(H):
            torch.mm(hh[i].float() if fp is None else fp[i],routing[i].t(),out=scores[i])
            scores[i].sigmoid_()
    assert bias.is_contiguous() and scores.is_contiguous()
    ids=torch.empty((H*rows,8),device=src.device,dtype=torch.long)
    ties=torch.empty((H*rows,),device=src.device,dtype=torch.bool)
    _select[(H*rows,)](scores,bias,ids,ties,rows,num_warps=1)
    idx=torch.nonzero(ties).flatten()
    if idx.numel():ids[idx]=(scores.view(-1,256).index_select(0,idx)+bias.index_select(0,idx//rows)).topk(8,dim=-1).indices
    ids=ids.view(H,rows,8)
    ww=torch.nn.functional.normalize(scores.gather(2,ids),p=1,dim=-1,eps=1e-12)*moe.route_scale
    ids,rank=ids.sort(2)
    ww=ww.gather(2,rank)
    flat=ids.flatten(1)
    order=argsort(flat)
    ends=torch.searchsorted(flat.gather(1,order),torch.arange(1,257,device=src.device).repeat(H,1)).int()
    return hh,ww,order,order//8,ends,ends.tolist()
def lower(x,w,offs,bounds):return torch.nn.functional.grouped_mm(x,w.transpose(1,2),offs=offs)
def take_rows(x,idx):return x.index_select(0,idx)
def do_heads(moe,options,interrupt,reader,src,out,routing,bias,group=16,batched=True):
    gemm=fastglu.cached_gate()
    rows,H,d=src.shape
    E,batch=moe.num_experts,options.experts_per_batch
    gate,down=reader.gate,reader.down
    assert (d,E,H)==(512,256,16) and H%group==0 and not gate.rotated and not down.rotated
    for h in range(H):
        interrupt()
        j=h%group
        if j==0:
            sl=slice(h,h+group)
            hh,ww,orders,takes,counts,cpu=route(src[:,sl],routing[sl],bias[sl],moe,batched)
        head,weights,order,tokens,ends=hh[j],ww[j],orders[j],takes[j],counts[j]
        ptr=torch.empty_like(order)
        parts=[]
        bounds=[0]+cpu[j]
        spans=[(h*E+i,h*E+min(i+batch,E)) for i in range(0,E,batch) if bounds[i]!=bounds[min(i+batch,E)]]
        events=[]
        for (lo,hi),(gs,ds) in zip(spans,reader.batches(spans)):
            a,b=lo-h*E,hi-h*E
            start,stop=bounds[a],bounds[b]
            take=tokens[start:stop]
            if len(events)>=2: events.pop(0).synchronize()
            offs=ends[a:b]-start
            wg=fastglu.decode(gs)
            hidden=gemm(take_rows(head,take),wg,offs)
            del wg
            wd=stream.unpack(down.fmt,ds)
            y=lower(hidden,wd,offs,bounds[a:b+1])
            assert y.is_contiguous() and y.dtype==torch.bfloat16
            parts.append(y)
            stable._pointers[(triton.cdiv(len(take),256),)](y,order[start:stop],ptr,len(take))
            del wd,hidden,y
            events.append(torch.cuda.current_stream().record_event())
        assert out.is_contiguous() and H==16 and weights.is_contiguous()
        stable._combine[(rows,)](ptr,weights,out[:,h],enable_fp_fusion=False,num_warps=4)
    return out.flatten(1)
heads=do_heads
