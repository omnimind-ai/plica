"""BF16 expert projections on rows in sorted expert order."""
import torch as t
import kernels

def packed(module,entries,head,counts):
    base=head*module.num_experts
    values=t.empty_like(entries)
    pair=t.empty((len(entries),4096),device=entries.device,dtype=entries.dtype)
    runs=[]
    start=0
    for i,n in enumerate(counts):
        if not n:continue
        stop=start+n
        local=base+i
        x=entries[start:stop]
        if n==1 or 17<=n<=32:
            a,b,_=module._expert_weights(local)
            pair[start:stop,:2048]=x@a
            pair[start:stop,2048:]=x@b
        else:
            t.mm(x,module.W_gate_up[local].t(),out=pair[start:stop])
        runs.append((start,stop,local))
        start=stop
    assert start==len(entries)
    mid=kernels.pair(pair)
    del pair
    for start,stop,index in runs:
        t.mm(mid[start:stop],module.W_down[index].t(),out=values[start:stop])
    return values

def native(module,entries,head,counts):
    base=head*module.num_experts
    last=base+module.num_experts
    ends=t.tensor(counts,device='cuda',dtype=t.int32).cumsum(0,dtype=t.int32)
    pair=t._grouped_mm(entries,module.W_gate_up[base:last].transpose(1,2),offs=ends)
    mid=kernels.pair(pair)
    del pair
    return t._grouped_mm(mid,module.W_down[base:last].transpose(1,2),offs=ends)

def tiled(module,entries,head,counts,join=True):
    """Consume each intermediate immediately and write into its final rows."""
    base=head*module.num_experts
    values=t.empty_like(entries)
    start=0
    for i,n in enumerate(counts):
        if not n:continue
        stop=start+n
        local=base+i
        x=entries[start:stop]
        if not join or n==1 or 17<=n<=32:
            a,b,_=module._expert_weights(local)
            mid=kernels.activation(x@a,x@b)
        else:
            mid=kernels.pair(x@module.W_gate_up[local].t())
        t.mm(mid,module.W_down[local].t(),out=values[start:stop])
        start=stop
    return values

def direct_out(module,entries,head,counts):
    return tiled(module,entries,head,counts,False)

def bounded(module,entries,head,counts,limit,fuse=False):
    """Limit live paired-activation bytes. Avoid creating very short tail GEMMs."""
    if fuse:import gate_fused
    base=head*module.num_experts
    y=t.empty_like(entries)
    start=0
    for i,n in enumerate(counts):
        if not n:continue
        stop=start+n
        local=base+i
        a=module.W_gate_up[local].t()
        b=module.W_down[local].t()
        if n==1 or 17<=n<=32:
            g,u=a.chunk(2,1)
            h=kernels.activation(entries[start:stop]@g,entries[start:stop]@u)
            t.mm(h,b,out=y[start:stop])
        else:
            pos=start
            while pos<stop:
                end=stop if stop-pos<limit+512 else pos+limit
                if fuse:
                    h=gate_fused.project(entries[pos:end],module.W_gate_up[local],
                                         2 if end-pos<=128 else 1)
                else:
                    h=kernels.pair(entries[pos:end]@a)
                t.mm(h,b,out=y[pos:end])
                pos=end
        start=stop
    return y
