"""On-demand NCCL distribution of packed layer tensors. No peer-side file copies."""
import threading
from direct import Stage,shard
from runtime import *
from stream import Packed
import torch.distributed as dist

def local_meta(meta,rank):
    result={}
    for name,spec in meta.items():
        if name=='__metadata__':continue
        if '.moe_mlp.W_' in name and not name.endswith('.comfy_quant'):
            dims=spec['shape']
            a,b=spec['data_offsets']
            assert dims[0]==4096 and (b-a)%2==0
            half=(b-a)//2
            spec=dict(spec,shape=[2048,*dims[1:]],data_offsets=[a+rank*half,a+(rank+1)*half])
        result[name]=spec
    return result

def plan(meta):
    # Local half of each expert tensor plus every replicated tensor.
    # Start each MoE weight matrix in its own cudaMalloc buffer so resident W_CODES are 256B-aligned.
    starts={m['data_offsets'][0] for k,m in meta.items() if '.moe_mlp.W_' in k and k.endswith(('.weight','.weight_scale'))}
    spans=[]
    for a,b in sorted(m['data_offsets'] for m in meta.values()):
        assert 0<=a<b
        if spans and spans[-1][1]==a and a not in starts:spans[-1][1]=b
        else:spans.append([a,b])
    return spans

class DevicePacked(Packed):
    def __init__(self,meta,buffers,nosync=False):
        self.meta=meta
        self.buffers=buffers
        self.total=0
        self.io=self.device_time=0.
        self.host_small={}
        if nosync:
            for k in meta:
                if k.endswith('.comfy_quant'):
                    self.host_small[k]=self._load_raw(k).cpu()
    def _load_raw(self,key,i=0,j=None):
        m=self.meta[key]
        dtype={'BF16':t.bfloat16,'F32':t.float32,'I8':t.int8,'U8':t.uint8,'F8_E4M3':t.float8_e4m3fn}[m['dtype']]
        a,b=m['data_offsets']
        for start,stop,buf in self.buffers:
            if start<=a<b<=stop:
                return buf[a-start:b-start].view(dtype).view(m['shape'] or [1])[i:j]
        raise ValueError(key)
    def tensor(self,key,i=0,j=None,dev=True):
        if not dev and i==0 and j is None and key in self.host_small:
            v=self.host_small[key]
            self.total+=v.numel()*v.element_size()
            return v
        v=self._load_raw(key,i,j)
        self.total+=v.numel()*v.element_size()
        return v if dev else v.cpu()

def distribute(meta,data,cpu,owner=0,group=None,nonblocking=False):
    buffers=[]
    for a,b in plan(meta):
        if cpu is not None:
            src=t.frombuffer(cpu,offset=data+a,count=b-a,dtype=t.uint8)
            v=src.cuda(non_blocking=nonblocking)
        else:
            v=t.empty(b-a,device='cuda',dtype=t.uint8)
        for chunk in v.split(1<<30):
            dist.broadcast(chunk,owner,group=group)
        buffers.append((a,b,v))
    return buffers

def materialize(src,layer,i):
    weights={name:src.build(f'block.layers.{i}.'+name,ref,4)
             for name,ref in layer.state_dict().items()}
    layer.load_state_dict(weights,assign=True,strict=True)
    return dict(io=src.io,h2d_and_wait=src.device_time,bytes=src.total)

def keep_local(meta,data,cpu):
    # Blocking copies allow immediate host-slot reuse. No BF16 cache expansion.
    return [(a,b,t.frombuffer(cpu,offset=data+a,count=b-a,dtype=t.uint8).cuda())
            for a,b in plan(meta)]

class DistributedLoader:
    def __init__(self,stop=40):
        self.rank=dist.get_rank()
        assert dist.get_world_size()==2
        self.stop=stop
        headers=[]
        if self.rank==0:
            for i in range(40):
                src=Packed(shard(i))
                headers.append((src.data,src.meta))
                src.f.close()
        from inference.infra import parallel
        self.headers=parallel.broadcast_object(headers)
        flags=os.environ['FEATURES'].split(',')
        self.double='double' in flags
        self.keep=set(range(2,38,4)) if 'keep9' in flags else set()
        if self.keep and not self.double:raise ValueError('keep9 requires double')
        self.cache={}
        self.stage=None
        self.nosync='nosync' in flags
        self.fastwin='fastwin' in flags
        self.wrap='wrap' in flags
        self.step_num=0
        self.keep_extra=set()
        self.local=set()
        ranges=None
        if 'local33' in flags:
            assert self.double and 'mapped' in flags and 'overlap' in flags and self.keep
            self.local={0,*range(1,32,2)}
            if 'replica25' in flags:
                self.local={0,*range(1,40,2),4,8,12,16}
            if 'replica31' in flags:
                self.local=set(range(40))-self.keep
                assert len(self.local)==31
            if 'keep15' in flags:
                self.keep_extra={4,8,12,16,20,24}
            elif 'keep19d' in flags:
                self.keep_extra={0,1,38,39,4,8,12,16,20,24}
            elif 'keep22d' in flags:
                if 'w4a8_moe' in flags or 'fp8_moe' in flags:
                    self.keep_extra={0,1,38,39,4,8,12,16,20,24,28,32,36}
                else:
                    self.keep_extra={0,1,38,39,4,12,20,28}
            elif 'keep18' in flags:
                self.keep_extra={4,8,12,16,20,24,28,32,36}
            elif 'keep17' in flags:
                self.keep_extra={0,1,38,39,4,12,20,28}
            elif 'keep19' in flags:
                self.keep_extra={0,1,38,39,4,8,12,16,20,24}
            elif 'keep20' in flags:
                self.keep_extra={0,1,38,39,4,8,12,16,20,24,28}
            elif 'keep22' in flags:
                self.keep_extra={0,1,38,39,4,8,12,16,20,24,28,32,36}
            elif 'keep25' in flags:
                self.keep_extra={0,1,38,39,4,8,12,16,20,24,28,32,36,5,13,21}
            assert self.keep_extra<=self.local
            assert self.keep.isdisjoint(self.local)
            ranges={}
            for i,(data,meta) in enumerate(self.headers):
                if i in self.local:
                    src=Packed(shard(i))
                    try:
                        assert src.data==data and src.meta==meta
                        spans=plan(local_meta(meta,self.rank))
                        ranges[i]=[(data+a,data+b) for a,b in spans]
                    finally:src.f.close()
                elif not self.rank:ranges[i]=None

        self.pre_targets=[]
        self.pre_futures={}
        self.pre_worker=None
        self.pre_stream=None
        if self.wrap and self.double and (self.rank==0 or ranges is not None):
            if stop==40 and ranges is not None and self.rank==1:
                self.pre_targets=[i for i in (0,1,4,8) if i in self.keep_extra]
            pre_set=set(self.pre_targets)
            step1=[i for i in range(stop) if i not in pre_set and (not self.rank or i in self.local)]
            will_cache=self.keep|self.keep_extra
            steady=[i for i in range(stop) if i not in will_cache and (not self.rank or i in self.local)]
            n_steps=1 if stop<40 else 16
            read_plan=step1+steady*max(0,n_steps-1)
            self.stage=EagerDoubleStage(stop,ranges,read_plan)
            if self.pre_targets:
                from concurrent.futures import ThreadPoolExecutor
                self.pre_worker=ThreadPoolExecutor(1,thread_name_prefix='precache')
                self.pre_stream=t.cuda.Stream()
                self._pre_ranges={i:ranges[i] for i in self.pre_targets}
                self._pre_started=False
        elif ranges is not None:
            self.stage=DoubleStage(stop,ranges)
        elif self.rank==0:
            self.stage=DoubleStage(stop) if self.double else Stage()

        self.transfer=self.worker=self.weight_group=self.pending=self.pending_target=None
        self.serial='serialcomm' in flags
        self.window=None
        if 'window' in flags:
            from concurrent.futures import ThreadPoolExecutor
            assert self.serial
            self.window=ThreadPoolExecutor(1,thread_name_prefix='window')
        if self.serial:
            assert self.double and 'mapped' in flags
            self.transfer=t.cuda.Stream()
        elif 'overlap' in flags:
            from concurrent.futures import ThreadPoolExecutor
            from datetime import timedelta
            assert self.double
            self.transfer=t.cuda.Stream()
            self.weight_group=dist.new_group(backend='nccl',timeout=timedelta(seconds=95))
            self.worker=ThreadPoolExecutor(1,thread_name_prefix='weights')

    def kickoff(self):
        if isinstance(self.stage,EagerDoubleStage):
            self.stage.kickoff()
        if self.pre_worker is not None and not self._pre_started:
            self._pre_started=True
            self._pre_stage=Stage(parallel=2,ranges=self._pre_ranges)
            last_idx=self.pre_targets[-1]
            def _load_one(idx):
                sec,n=self._pre_stage.fetch(shard(idx),self._pre_ranges[idx])
                data,meta=self.headers[idx]
                local=local_meta(meta,self.rank)
                with t.no_grad(),t.cuda.device(0),t.cuda.stream(self.pre_stream):
                    bufs=[(a,b,t.frombuffer(self._pre_stage.buf,offset=data+a,count=b-a,dtype=t.uint8).cuda())
                          for a,b in plan(local)]
                    self.pre_stream.synchronize()
                    dp=DevicePacked(local,bufs,nosync=self.nosync)
                if idx==last_idx:
                    self._pre_stage.close()
                    self._pre_stage=None
                return dp,dict(disk_s=sec,file_bytes=n,local_read=True,distribute_wall=0.,network_bytes=0,
                               local_fill=sum(b-a for a,b,_ in bufs))
            for idx in self.pre_targets:
                self.pre_futures[idx]=self.pre_worker.submit(_load_one,idx)

    def prepare(self,i):
        data,meta=self.headers[i]
        info=dict(disk_s=0.,file_bytes=0,exposed_s=0.)
        cpu=None
        if self.rank==0 or i in self.local:
            if isinstance(self.stage,EagerDoubleStage):
                info=self.stage.consume(i)
                cpu=info['_buf']
            elif self.double:
                next_i=next((j for j in range(i+1,self.stop) if j not in self.cache
                             and (not self.rank or j in self.local)),None)
                info=self.stage.consume(i,next_i)
                cpu=self.stage.buf
            else:
                info=self.stage.consume(i)
                cpu=self.stage.buf
        if i in self.local:
            info.update(distribute_wall=0.,network_bytes=0,local_read=True)
            return i,info,[]
        if not self.rank and cpu is None and self.stage is not None:
            cpu=self.stage.buf
        peer=local_meta(meta,1)
        start=time.perf_counter()
        buffers=distribute(peer,data,cpu if not self.rank else None,group=self.weight_group,nonblocking=self.serial)
        if self.transfer and not self.serial:
            self.transfer.synchronize()
        info.update(distribute_wall=time.perf_counter()-start,network_bytes=sum(b-a for a,b,_ in buffers))
        return i,info,buffers

    def prefetch(self,i):
        with t.no_grad(),t.cuda.device(0),t.cuda.stream(self.transfer):
            return self.prepare(i)

    def install_order(self,model):
        if self.wrap and isinstance(self.stage,EagerDoubleStage) and self.rank==1:
            # Start Rank 1's L00 & L01 disk prefetch strictly AFTER ready barrier inside runner.generate()!
            import generate as gen
            orig_gen=gen.StreamedPipeline.generate
            loader_ref=self
            def gen_with_peer_kickoff(pipe_self,req):
                loader_ref.kickoff()
                return orig_gen(pipe_self,req)
            gen.StreamedPipeline.generate=gen_with_peer_kickoff
        if not self.serial:return
        def submit(i,background=False):
            j=i+1
            if j>=self.stop or j in self.cache or j in self.pre_futures:return
            assert self.pending is None
            self.pending_target=j
            self.pending=(self.window.submit(self.prefetch,j)
                          if background and self.window else self.prefetch(j))
        def before_route(route,i):
            def invoke(*args):
                submit(i,True)
                return route(*args)
            return invoke
        def finish_before_exchange(experts):
            def invoke(*args):
                start=time.perf_counter()
                result=experts(*args)
                done=time.perf_counter()
                if not (self.fastwin and self.pending_target in self.local):
                    self.join_window()
                    if self.pending is not None:
                        info=self.pending[1]
                        info['producer_experts_cpu_s']=done-start
                        info['producer_join_s']=time.perf_counter()-done
                return result
            return invoke
        for i,layer in enumerate(model.block.layers):
            if hasattr(layer.mlp,'moe_mlp'):
                m=layer.mlp.moe_mlp
                m._route=before_route(m._route,i)
                if self.window:m._experts=finish_before_exchange(m._experts)
            else:
                layer.mlp.register_forward_pre_hook(lambda m,a,i=i:submit(i))

    def join_window(self):
        if self.pending is not None and hasattr(self.pending,'result'):
            self.pending=self.pending.result()

    def receive(self,i):
        start=time.perf_counter()
        if self.serial:
            if self.pending is None:
                assert all(k in self.cache for k in range(i))
                self.pending=self.prefetch(i)
            elif hasattr(self.pending,'result'):
                self.pending=self.pending.result()
            actual,info,buffers=self.pending
            self.pending=None
            self.pending_target=None
            self.transfer.synchronize()
            if self.rank:
                for _,_,v in buffers:v.record_stream(t.cuda.current_stream())
        elif self.worker:
            if self.pending is None:self.pending=self.worker.submit(self.prefetch,i)
            actual,info,buffers=self.pending.result()
            self.pending=None
            if self.rank:
                for _,_,v in buffers:v.record_stream(t.cuda.current_stream())
        else:
            actual,info,buffers=self.prepare(i)
        if actual!=i:raise RuntimeError((i,actual))
        info.update(receive_s=time.perf_counter()-start)
        return info,buffers

    def __call__(self,model,i):
        if i==0:
            self.step_num+=1
            if self.step_num==1 and self.wrap:
                self.kickoff()
            elif self.step_num==2 and self.wrap:
                # Step 1 already synchronized at i=39; release fragmented Step-1 blocks back to UMA once.
                t.cuda.empty_cache()
        layer=model.block.layers[i]
        data,meta=self.headers[i]
        info=dict(disk_s=0.,file_bytes=0,exposed_s=0.)
        if i in self.pre_futures:
            w0=time.perf_counter()
            dp,pinfo=self.pre_futures.pop(i).result()
            wait_s=time.perf_counter()-w0
            self.cache[i]=dp
            stats=materialize(self.cache[i],layer,i)
            pinfo['exposed_s']=wait_s
            pinfo['receive_s']=wait_s
            return layer,dict(**stats,**pinfo)
        if i in self.cache:
            self.cache[i].total=0
            stats=materialize(self.cache[i],layer,i)
            if i in self.keep_extra:
                out_info=dict(info,network_bytes=0,distribute_wall=0.,
                              local_read=False,local_resident=True)
                return layer,dict(**stats,**out_info)
            return layer,dict(**stats,**info,network_bytes=0,distribute_wall=0.,resident=True)

        info,buffers=self.receive(i)
        is_eager=isinstance(self.stage,EagerDoubleStage)
        slot_id=info.pop('_slot',None)
        cpu=info.pop('_buf',None) if is_eager else (self.stage.buf if self.stage else None)
        mapping=info.pop('_view',None) if is_eager else (self.stage.mapping if self.double else None)
        peer=local_meta(meta,1)

        if i in self.keep:
            local=local_meta(meta,self.rank)
            if not self.rank:
                del buffers
                buffers=keep_local(local,data,cpu)
            if is_eager and slot_id is not None:
                self.stage.release_slot(slot_id,None)
            self.cache[i]=DevicePacked(local,buffers,nosync=self.nosync)
            stats=materialize(self.cache[i],layer,i)
            info.update(fill=sum(b-a for a,b,_ in buffers))
        elif i in self.keep_extra:
            del buffers
            local=local_meta(meta,self.rank)
            bufs=keep_local(local,data,cpu)
            if is_eager and slot_id is not None:
                self.stage.release_slot(slot_id,None)
            self.cache[i]=DevicePacked(local,bufs,nosync=self.nosync)
            stats=materialize(self.cache[i],layer,i)
            info.update(local_fill=sum(b-a for a,b,_ in bufs))
        elif not self.rank or i in self.local:
            del buffers
            if mapping:
                from uma import MappedPacked
                src=MappedPacked(shard(i),mapping)
                src._mapping=mapping
                holder={'released':False}
                if is_eager and slot_id is not None:
                    def rel_cb(wfn,sid=slot_id,h=holder):
                        if not h['released']:
                            h['released']=True
                            self.stage.release_slot(sid,wfn)
                    src._slot_cb=rel_cb
            else:
                src=Packed(shard(i))
            src.staged=cpu
            src.meta=local_meta(meta,self.rank)
            try:stats=materialize(src,layer,i)
            finally:
                if mapping:
                    if is_eager and slot_id is not None:
                        if not holder['released'] and not getattr(src,'_claimed_cb',False):
                            ev=t.cuda.Event()
                            ev.record()
                            src._slot_cb(ev.synchronize)
                    else:
                        mapping.record()
                elif is_eager and slot_id is not None:
                    self.stage.release_slot(slot_id,None)
                src.f.close()
            if not self.double and i+1<self.stop:self.stage.submit(i+1)
        else:
            stats=materialize(DevicePacked(peer,buffers,nosync=self.nosync),layer,i)
        if self.worker:
            j=next((k for k in range(i+1,self.stop) if k not in self.cache),None)
            if j is not None:
                self.pending=self.worker.submit(self.prefetch,j)
        return layer,dict(**stats,**info)

    def close(self):
        if self.pre_worker is not None:
            self.pre_worker.shutdown(wait=True)
            if getattr(self,'_pre_stage',None) is not None:
                self._pre_stage.close()
                self._pre_stage=None
        if self.window:self.window.shutdown()
        if self.serial:self.transfer.synchronize()
        if self.worker:
            self.worker.shutdown()
            dist.destroy_process_group(self.weight_group)
        self.cache.clear()
        if self.stage:self.stage.close()


class EagerDoubleStage:
    """Zero-stall 2-slot pipeline: background reader waits on per-slot CUDA event before preadv."""
    def __init__(self,stop,ranges,read_plan):
        flags=os.environ['FEATURES'].split(',')
        nslots=3 if 'stage3' in flags else 2
        self.slots=[Stage(ranges=ranges) for _ in range(nslots)]
        self.views=[None]*nslots
        self.mapped='mapped' in flags
        self.stop=stop
        self.plan=list(read_plan)
        self.lock=threading.Lock()
        self.started=False
        self.submit_idx=0
        self.consume_idx=0
        self.buf=None
        self.mapping=None

    def kickoff(self):
        with self.lock:
            if self.started:return
            self.started=True
            n=min(len(self.slots),len(self.plan))
            for s in range(n):
                self.slots[s].submit(self.plan[self.submit_idx],None)
                self.submit_idx+=1

    def consume(self,i):
        self.kickoff()
        with self.lock:
            s=self.consume_idx%len(self.slots)
            self.consume_idx+=1
        slot=self.slots[s]
        stats=slot.consume(i)
        view=None
        if self.mapped:
            if self.views[s] is None:
                from uma import Mapping
                self.views[s]=Mapping(slot.buf)
            view=self.views[s]
            stats['mapped_bytes']=view.size
        self.buf=slot.buf
        self.mapping=view
        stats['_slot']=s
        stats['_buf']=slot.buf
        stats['_view']=view
        return stats

    def release_slot(self,s,wait_fn=None):
        with self.lock:
            if self.submit_idx>=len(self.plan):
                return
            nxt=self.plan[self.submit_idx]
            self.submit_idx+=1
            self.slots[s].submit(nxt,wait_fn)

    def close(self):
        for slot in self.slots:slot.wait_idle()
        for view in self.views:
            if view is not None:view.close()
        for slot in self.slots:slot.close()


class DoubleStage:
    """Consume one fully read shard while I/O fills the next slot (2 or 3 slots)."""
    def __init__(self,stop,ranges=None):
        flags=os.environ['FEATURES'].split(',')
        nslots=3 if 'stage3' in flags else 2
        self.slots=[Stage(ranges=ranges) for _ in range(nslots)]
        self.views=[None]*nslots
        self.mapping=None
        self.mapped='mapped' in flags
        self.stop=stop
        self.current=None
        self.buf=None

    def consume(self,i,next_i):
        n=len(self.slots)
        if self.current is None:
            self.current=0
        else:
            self.current=(self.current+1)%n
        slot=self.slots[self.current]
        stats=slot.consume(i)
        self.buf=slot.buf
        if self.mapped:
            if self.views[self.current] is None:
                from uma import Mapping
                self.views[self.current]=Mapping(self.buf)
            self.mapping=self.views[self.current]
            stats['mapped_bytes']=self.mapping.size
        if next_i is not None:
            nxt=(self.current+1)%n
            if self.views[nxt] is not None:self.views[nxt].wait()
            self.slots[nxt].submit(next_i)
        return stats

    def close(self):
        for slot in self.slots:slot.wait_idle()
        for view in self.views:
            if view is not None:view.close()
        for slot in self.slots:slot.close()
