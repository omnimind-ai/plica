"""Double-buffer verified local safetensors layers in unified memory."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import json,logging,time
import torch
from backend import stream

def fill(path,view,start,end):
    with path.open('rb',buffering=0) as f:
        f.seek(start)
        while start<end:
            n=f.readinto(view[start:min(start+2**20,end)])
            if not n:
                raise EOFError(path)
            start+=n

def fill_part(path,view,offset,start,size):
    with path.open('rb',buffering=0) as f:
        f.seek(start)
        while size:
            n=f.readinto(view[offset:offset+min(size,2**20)])
            if not n: raise EOFError(path)
            size-=n
            offset+=n

class Cache:
    def __init__(self,path,dev):
        with path.open('rb') as f:
            size=int.from_bytes(f.read(8),'little')
            self.base=size+8
            self.meta=json.loads(f.read(size))
        self.dev=dev
        self.offsets={}
        pos=0
        for k,v in self.meta.items():
            if k=='__metadata__':continue
            a,b=v['data_offsets']
            self.offsets[k]=(pos,pos+b-a)
            pos+=(b-a+255)//256*256

    def get(self,handle,key):
        if key.endswith('.comfy_quant'):
            return handle.get_tensor(key)
        m=self.meta[key]
        a,b=self.offsets[key]
        dtype={'F32':torch.float32,'BF16':torch.bfloat16,'U8':torch.uint8,'F8_E4M3':torch.float8_e4m3fn}[m['dtype']]
        return self.dev[a:b].view(dtype).reshape(m['shape'])

@contextmanager
def stage(files,workers):
    layers=files[1:]
    capacity=max(path.stat().st_size for path in layers)
    import ctypes as ct
    rt=ct.CDLL("libcudart.so.13")
    def mapped(host):
        ptr=ct.c_void_p()
        code=rt.cudaHostGetDevicePointer(ct.byref(ptr),ct.c_void_p(host.data_ptr()),0)
        if code: raise RuntimeError(code)
        storage=torch._C._construct_storage_from_data_pointer(ptr.value,torch.device('cuda:0'),host.numel())
        return torch.empty(0,dtype=torch.uint8,device='cuda').set_(storage,0,(host.numel(),),(1,))
    hosts=[torch.empty(capacity+65536,dtype=torch.uint8,pin_memory=True) for _ in range(2)]
    devs=[mapped(h) for h in hosts]
    orig=stream.run_layer
    def prepare(i):
        path=layers[i]
        cache=Cache(path,devs[i%2])
        view=memoryview(hosts[i%2].numpy())
        futures=[]
        for key,(x,y) in cache.offsets.items():
            a,b=cache.meta[key]['data_offsets']
            assert y<=len(view)
            for start in range(a,b,32*1024**2):
                futures.append(pool.submit(fill_part,path,view,x+start-a,cache.base+start,min(b-start,32*1024**2)))
        for task in futures:
            task.result()
        return cache
    pending=None
    def run(path,index,hidden,rope,ctx,cfg,options,interrupt,cache):
        nonlocal pending
        assert path==layers[index] and not options.prefetch
        start=time.perf_counter()
        current=pending.result() if pending else prepare(index)
        wait=time.perf_counter()-start
        pending=producer.submit(prepare,index+1) if index+1<len(layers) else None
        result=orig(path,index,hidden,rope,ctx,cfg,options,interrupt,current)
        torch.cuda.synchronize()
        logging.info("Layer %d read wait %.3f s, elapsed %.3f s",index,wait,time.perf_counter()-start)
        return result
    with ThreadPoolExecutor(workers) as pool,ThreadPoolExecutor(1) as producer,patch.object(stream,'run_layer',run):
        try:
            yield
        finally:
            torch.cuda.synchronize()
