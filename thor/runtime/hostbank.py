"""Keep nonexpert weights registered. Allow native kernels to use pageable bank inputs on Thor."""
from contextlib import contextmanager,ExitStack
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import mmap,torch,time,ctypes as ct
import mapped,early,pagepool,pools,drain,fastglu,vec,twin
from backend import stream
from functools import partial
from pools import rt,P,B,I,check
def validate():
    for key in [18,88,100]:
        flag=I()
        check(rt.cudaDeviceGetAttribute(ct.byref(flag),key,0))
        assert flag.value==1,key
def alias(t):
    assert t.device.type=='cpu' and t.is_contiguous() and t.dtype==torch.uint8
    return pools.devview(t.data_ptr(),len(t))
class Cache(mapped.Cache):
    def get(self,f,k):
        if not early.expert(k):return super().get(f,k)
        a,b=self.offsets[k]
        m=self.meta[k]
        dtype={'F8_E4M3':torch.float8_e4m3fn,'U8':torch.uint8}[m['dtype']]
        return self.expert_dev[a:b].view(dtype).reshape(m['shape'])
def layout(path,pair,host,chunk,pool,barrier,blocks):
    dev,expert_dev,kind=pair
    obj=Cache(path,dev)
    use_file=kind=='file'
    if use_file:
        with path.open('rb') as f:
            obj.mm=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY)
        obj.buf=torch.frombuffer(obj.mm,dtype=torch.uint8)
        obj.expert_dev=alias(obj.buf)
    else:obj.expert_dev=expert_dev
    view=memoryview(host.numpy())
    cursor=[0,0]
    jobs=[[],[]]
    for key in obj.offsets:
        a,b=obj.meta[key]['data_offsets']
        start=obj.base+a
        bank=int(early.expert(key))
        x=cursor[bank]
        cursor[bank]=x+(b-a+255)//256*256
        if bank and use_file:
            assert start>=4 and start+b-a+4<=len(obj.buf)
            obj.offsets[key]=(start,start+b-a)
            off=start//4096*4096
            end=start+b-a+4
            for j in range(off,end,chunk):
                jobs[bank].append((obj.mm.madvise,22,j,min(chunk,end-j)))
            continue
        obj.offsets[key]=(x,x+b-a)
        y=x+bank*len(dev)
        assert y+b-a<=len(view) and (bank or cursor[0]<=len(dev))
        for j in range(0,b-a,chunk):
            jobs[bank].append((early.readall,path,view,y+j,start+j,min(b-a-j,chunk)))
    core,obj.bank=([pool.submit(fn,*args) for fn,*args in work] for work in jobs)
    for task in core:task.result()
    return obj
@contextmanager
def storage(kind,stats):
    torch.cuda.set_device(0)
    validate()
    reg=768<<20
    size=reg+(7247757312 if kind!='file' else 0)+(65536 if kind=='direct' else 0)
    if pagepool.available()<size+(24<<30):raise RuntimeError('insufficient memory')
    t=time.perf_counter()
    mm=mmap.mmap(-1,size,mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS,mmap.PROT_READ|mmap.PROT_WRITE)
    host=torch.frombuffer(mm,dtype=torch.uint8)
    address=host.data_ptr()
    # Allocate pages in parallel without changing the system's page policy.
    if kind!='lazy':
        with ThreadPoolExecutor(8) as pool:
            futures=[pool.submit(ct.memset,address+i,0,min(32<<20,size-i)) for i in range(0,size,32<<20)]
            for job in futures:job.result()
    t1=time.perf_counter()
    check(rt.cudaHostRegister(P(address),B(reg),I(2)))
    try:
        ptr=P()
        check(rt.cudaHostGetDevicePointer(ct.byref(ptr),P(address),I(0)))
        dev=pools.devview(ptr.value,reg)
        expert_dev=None if kind=='file' else alias(host[reg:])
        stats.setdefault('slots',[]).append([t1-t,time.perf_counter()-t1,pagepool.available()//1024])
        yield host,(dev,expert_dev,kind)
    finally:
        torch.cuda.synchronize()
        check(rt.cudaHostUnregister(P(address)))
class Slots(drain.Slots):
    kind='anonymous'
    def allocate(self,size):
        start=time.perf_counter()
        validate()
        counts=2+min(len(self.selected),max(0,(pagepool.available()-(32<<30))//((768<<20)+7247757312)-2))
        self.held=self.selected[:counts-2]
        self.stats.update(page_mode=self.kind,total_slots=counts,retire_s={})
        self.stacks=[]
        self.done=[]
        hosts,devs=[],[]
        for j in range(counts):
            ctx=self.ctx.enter_context(ExitStack())
            self.stacks.append(ctx)
            hh,dd=ctx.enter_context(storage(self.kind,self.stats))
            hosts.append(hh)
            devs.append(dd)
        self.stats['allocation_s']=time.perf_counter()-start
        return hosts,devs
    def configure(self,stack,a):
        stack.enter_context(patch.object(early,'layout',layout))
        impl=twin
        if self.kind in ('file','direct'):
            import unaligned
            impl=unaligned
        stack.enter_context(patch.object(fastglu,'decode',partial(impl.unpack,gate=True,threads=128,variant=5)))
        if self.kind in ('file','direct'):
            stack.enter_context(patch.object(stream,'unpack',partial(unaligned.down,threads=512,variant=8)))
        return a
