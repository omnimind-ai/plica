"""Measure page preparation vs CUDA registration in task-private mappings."""
import mmap,ctypes as c,torch,time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager,ExitStack
from pools import check,P,B,I,rt,devview
from pathlib import Path
def available():
    return next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
@contextmanager
def storage(size,mode='base',count=2,stats=None):
    start=time.perf_counter()
    torch.cuda.set_device(0)
    if stats is None:stats={}
    hosts=[]
    devs=[]
    owned=[]
    size=(size+4095)//4096*4096
    with ExitStack() as stack:
        for i in range(count):
            if available()<size+(24<<30):raise RuntimeError('insufficient memory')
            t0=time.perf_counter()
            if mode=='torch':
                raw=torch.empty(size+4096,dtype=torch.uint8)
                offset=(-raw.data_ptr())%4096
                host=raw[offset:offset+size]
            else:
                mm=mmap.mmap(-1,size,mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS,mmap.PROT_READ|mmap.PROT_WRITE)
                owned.append(mm)
                if mode=='base':mm.madvise(mmap.MADV_NOHUGEPAGE)
                elif mode=='huge':mm.madvise(mmap.MADV_HUGEPAGE)
                else:assert mode=='auto'
                host=torch.frombuffer(mm,dtype=torch.uint8)
            ptr=host.data_ptr()
            assert ptr%4096==0
            with ThreadPoolExecutor(8) as pool:
                jobs=[pool.submit(c.memset,ptr+a,0,min(size-a,32<<20)) for a in range(0,size,32<<20)]
                for job in jobs:job.result()
            t1=time.perf_counter()
            check(rt.cudaHostRegister(P(ptr),B(size),I(2)))
            stack.callback(lambda p:check(rt.cudaHostUnregister(p)),P(ptr))
            d=P()
            check(rt.cudaHostGetDevicePointer(c.byref(d),P(ptr),I(0)))
            hosts.append(host)
            devs.append(devview(d.value,size))
            t2=time.perf_counter()
            stats.setdefault('slots',[]).append([t1-t0,t2-t1,available()//1024])
        stats['allocation_s']=time.perf_counter()-start
        try:yield hosts,devs
        finally:
            torch.cuda.synchronize()
            end=time.perf_counter()
    stats['unregister_s']=time.perf_counter()-end
