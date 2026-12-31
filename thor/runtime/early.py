"""Issue nonexpert tensors first. No reads from expert views until their futures complete."""
import time,logging,os,ctypes as ct
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import torch
from backend import stream
import mapped,textpipe
def expert(k):
    return ('.moe_mlp.W_gate_up.' in k or '.moe_mlp.W_down.' in k) and k.endswith(('.weight','.weight_scale'))
def readall(path,view,offset,start,size):
    with path.open('rb',buffering=0) as f:
        f.seek(start)
        while size:
            n=f.readinto(view[offset:offset+size])
            if not n:raise EOFError
            start+=n
            offset+=n
            size-=n
def layout(path,dev,host,chunk,pool,early,blocks):
    obj=mapped.Cache(path,dev)
    view=memoryview(host.numpy())
    jobs=[[],[]]
    for key,(x,y) in obj.offsets.items():
        a,b=obj.meta[key]['data_offsets']
        assert y<=len(view) and b-a==y-x
        kinds=int(early and expert(key))
        for start in range(a,b,chunk):
            jobs[kinds].append((x+start-a,obj.base+start,min(b-start,chunk)))
    read=readall if blocks else mapped.fill_part
    # Queue order guarantees the next nonexpert batch cannot pass the current bank.
    core,bank=([pool.submit(read,path,view,*part) for part in g] for g in jobs)
    for job in core:job.result()
    obj.bank=bank
    return obj
@contextmanager
def runstage(files,workers,hosts,devs,*,early=True,chunk=32,blocks=False,stats=None,report=None,held=(),retire=None):
    layers=files[1:]
    orig=stream.run_layer
    experts=stream._experts
    pending=current=None
    if stats is None:stats={}
    stats.update(read_mode='expert barrier' if early else 'layer barrier',workers=workers,chunk_mib=chunk,readall=blocks,core_wait_s=0.,bank_wait_s=0.)
    slot={idx:2+j for j,idx in enumerate(held)}
    resident={}
    if held:
        stats.update(held=list(held),held_hits=0,held_bytes=sum(layers[i].stat().st_size for i in held))
    step=0
    def prepare(i):
        if i in resident:
            stats['held_hits']+=1
            return resident[i]
        j=slot.get(i,i%2)
        buf=layout(layers[i],devs[j],hosts[j],chunk<<20,pool,early,blocks)
        if i in slot:resident[i]=buf
        return buf
    def await_bank():
        if current.bank:
            t=time.perf_counter()
            for job in current.bank:job.result()
            current.bank=[]
            stats['bank_wait_s']+=time.perf_counter()-t
    def run_experts(*a,**kw):
        await_bank()
        return experts(*a,**kw)
    def run(path,index,hidden,rope,ctx,cfg,options,interrupt,cache):
        nonlocal pending,current,step
        if index==0:step+=1
        assert path==layers[index] and not options.prefetch
        start=time.perf_counter()
        bank=stats['bank_wait_s']
        current=pending.result() if pending else prepare(index)
        core=time.perf_counter()-start
        stats['core_wait_s']+=core
        pending=producer.submit(prepare,index+1) if index+1<len(layers) else None
        try:
            return orig(path,index,hidden,rope,ctx,cfg,options,interrupt,current)
        finally:
            await_bank()
            torch.cuda.synchronize()
            if retire is not None and index in resident and step==retire.last_step:
                del resident[index]
                current=None
                retire.release(slot[index],hosts,devs)
            wait=stats['bank_wait_s']-bank
            elapsed=time.perf_counter()-start
            logging.info('Layer %d read wait %.3f s, elapsed %.3f s, core %.4f bank %.4f',index,core+wait,elapsed,core,wait)
            if report is not None:report(index,core,wait,elapsed)
    with ThreadPoolExecutor(workers) as pool,ThreadPoolExecutor(1) as producer,patch.object(stream,'run_layer',run),patch.object(stream,'_experts',run_experts):
        try:yield
        finally:torch.cuda.synchronize()
@contextmanager
def stage(files,workers=8,*,mode="pinned",stats=None,**kw):
    import pools
    if stats is None:stats={}
    stats['allocation']=mode
    capacity=max(p.stat().st_size for p in files[1:])+65536
    with pools.storage(capacity,mode,2,stats) as (hosts,devs):
        with runstage(files,workers,hosts,devs,stats=stats,**kw):yield
io_stage=stage
