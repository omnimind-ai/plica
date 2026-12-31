"""Thor host/GPU coherent buffer ownership, with explicit cleanup after both queues drain."""
import ctypes as c
import torch,time
from contextlib import contextmanager,ExitStack
from concurrent.futures import ThreadPoolExecutor
import textpipe
rt=c.CDLL('libcudart.so.13')
P,I,B=c.c_void_p,c.c_int,c.c_size_t
def check(rc):
    if rc:raise RuntimeError(f'CUDA runtime {rc}')
def devview(ptr,n):
    mem=torch._C._construct_storage_from_data_pointer(ptr,torch.device('cuda:0'),n)
    return torch.empty(0,dtype=torch.uint8,device='cuda:0').set_(mem,0,(n,),(1,))
def attrs():
    for key in [18,88,89]:
        flag=I()
        check(rt.cudaDeviceGetAttribute(c.byref(flag),key,0))
        if flag.value!=1:raise RuntimeError(f'attribute {key} unsupported')
@contextmanager
def storage(size,mode,count=2,stats=None):
    start=time.perf_counter()
    if stats is None:stats={}
    hosts=[]
    aliases=[]
    with ExitStack() as stack:
        for i in range(count):
            if mode=='managed':
                attrs()
                ptr=P()
                check(rt.cudaMallocManaged(c.byref(ptr),B(size),I(1)))
                stack.callback(lambda p:check(rt.cudaFree(p)),ptr)
                host=torch.frombuffer((c.c_uint8*size).from_address(ptr.value),dtype=torch.uint8)
                alias=devview(ptr.value,size)
            elif mode=='registered':
                raw=torch.empty(size+4096,dtype=torch.uint8)
                shift=(-raw.data_ptr())%4096
                host=raw[shift:shift+size]
                with ThreadPoolExecutor(8) as pool:
                    jobs=[pool.submit(c.memset,host.data_ptr()+a,0,min(size-a,32<<20)) for a in range(0,size,32<<20)]
                    for j in jobs:j.result()
                check(rt.cudaHostRegister(P(host.data_ptr()),B(size),I(2)))
                stack.callback(lambda p:check(rt.cudaHostUnregister(p)),P(host.data_ptr()))
                ptr=P()
                check(rt.cudaHostGetDevicePointer(c.byref(ptr),P(host.data_ptr()),I(0)))
                alias=devview(ptr.value,size)
            else:
                assert mode=='pinned'
                host=torch.empty(size,dtype=torch.uint8,pin_memory=True)
                alias=textpipe.alias(host)
            assert host.is_contiguous() and alias.data_ptr()%256==0
            hosts.append(host)
            aliases.append(alias)
        stats['allocation_s']=time.perf_counter()-start
        try:yield hosts,aliases
        finally:
            torch.cuda.synchronize()
            end=time.perf_counter()
    stats['release_s']=time.perf_counter()-end
