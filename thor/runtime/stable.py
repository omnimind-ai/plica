"""Fixed ascending expert order without atomics, preserve BF16 products and FP32 scaling."""
import triton,torch
import triton.language as tl
from fastglu import top8,stream,decode,cached_gate
@triton.jit
def _pointers(Y,Order,Ptr,Size):
    i=tl.program_id(0)*256+tl.arange(0,256)
    slot=tl.load(Order+i,i<Size,0)
    addr=Y.to(tl.int64)+i.to(tl.int64)*1024
    tl.store(Ptr+slot,addr,i<Size)
@triton.jit
def _combine(Ptr,W,Out):
    row=tl.program_id(0)
    col=tl.arange(0,512)
    out=tl.full((512,),0.,tl.float32)
    for j in tl.static_range(8):
        a=tl.load(Ptr+row*8+j)
        p=tl.multiple_of(a.to(tl.pointer_type(tl.bfloat16)),16)
        scale=tl.load(W+row*8+j)
        y=tl.load(p+col).to(tl.float32)
        out=tl.inline_asm_elementwise(
          "{ .reg .f32 v; mul.rn.f32 v, $1, $2; add.rn.f32 $0, $3, v; }",
          constraints="=f,f,f,f",dtype=tl.float32,is_pure=True,pack=1,args=[y,scale,out])
    tl.store(Out+row*16*512+col,out)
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
        ids,rank=ids.sort(1)
        weights=weights.gather(1,rank)
        flat=ids.flatten()
        order=flat.argsort(stable=True)
        ends=torch.searchsorted(flat[order],torch.arange(1,E+1,device=src.device)).int()
        tokens=order//moe.top_k
        ptr=torch.empty_like(order)
        parts=[]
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
            assert y.is_contiguous() and y.dtype==torch.bfloat16
            parts.append(y)
            _pointers[(triton.cdiv(len(take),256),)](y,order[start:stop],ptr,len(take))
            del wd,hidden,y
            events.append(torch.cuda.current_stream().record_event())
        assert out.is_contiguous() and H==16 and weights.is_contiguous()
        _combine[(rows,)](ptr,weights,out[:,h],enable_fp_fusion=False,num_warps=4)
    return out.flatten(1)
