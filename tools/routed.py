"""Head-local routed experts for MAGI-2. Preserve expert calls, change reduction."""
import torch as t
from inference.model import magi2 as magi
import kernels

def apply_experts(module,entries,head,counts):
    results=t.empty_like(entries)
    at=0
    for index,num in enumerate(counts):
        if num:
            a,b,c=module._expert_weights(head*module.num_experts+index)
            inp=entries[at:at+num]
            mid=magi.swiglu7_pair(inp@a,inp@b).to(entries.dtype)
            results[at:at+num]=mid@c
            at+=num
    return results

def sort_rows(flat):
    return flat.argsort(stable=True)

def gather_rows(x,weights,order,k):
    return x.index_select(0,order//k),weights.flatten()[order]

def count_rows(flat,n):
    return t.bincount(flat,minlength=n).tolist()

def batch_counts(ids,n):
    flat=ids.flatten(1)
    counts=t.zeros((len(ids),n),device=ids.device,dtype=t.int32)
    counts.scatter_add_(1,flat,t.ones_like(flat,dtype=t.int32))
    return counts,counts.tolist()

def take_counts(batch,h):
    return batch[1][h]

def ordered_experts(self,x,probs,ids,expand=False,batch=False):
    assert self.top_k==8 and self.local_heads==x.size(1) and self.head_start+self.local_heads<=self.num_heads
    out=t.empty(x.shape,device=x.device,dtype=x.dtype)
    ready=batch_counts(ids,self.num_experts) if batch else None
    for head in range(x.size(1)):
        flat=ids[head].flatten()
        order=sort_rows(flat)
        inv=None
        if expand:
            entries,weights,inv=kernels.expand_rows(x[:,head],probs[head],order,2)
        else:
            entries,weights=gather_rows(x[:,head],probs[head],order,self.top_k)
        counts=take_counts(ready,head) if batch else count_rows(flat,self.num_experts)
        values=apply_experts(self,entries,head,counts)
        kernels.combine(values,weights,order,out,head,inv)
        del values,entries
    return out

def joined_experts(module,entries,head,counts):
    output=t.empty_like(entries)
    base=head*module.num_experts
    at=0
    for i,n in enumerate(counts):
        if n:
            joint=entries[at:at+n]@module.W_gate_up[base+i].t()
            mid=kernels.pair(joint)
            output[at:at+n]=mid@module.W_down[base+i].t()
            at+=n
    return output
