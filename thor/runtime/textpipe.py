"""Read verified Qwen decoder weights into two alternating CUDA-mapped buffers."""
import json,time,math
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import torch
from backend import text
from mapped import fill_part
import ctypes as ct
rt=ct.CDLL("libcudart.so.13")
def alias(host):
    assert host.is_pinned() and host.is_contiguous()
    ptr=ct.c_void_p()
    code=rt.cudaHostGetDevicePointer(ct.byref(ptr),ct.c_void_p(host.data_ptr()),0)
    if code: raise RuntimeError(code)
    storage=torch._C._construct_storage_from_data_pointer(ptr.value,torch.device('cuda:0'),host.nbytes)
    return torch.empty(0,dtype=host.dtype,device='cuda').set_(storage,0,host.shape,host.stride())

def encode_text(root,prompt,device,workers=8):
    source=text._Weights(root)
    layers=[{} for _ in range(text.FEATURE_LAYER+1)]
    sizes=[0]*len(layers)
    prefix=text.PREFIX+"layers."
    for path in sorted(root.glob("*.safetensors")):
        with path.open("rb") as f:
            n=int.from_bytes(f.read(8),"little")
            meta=json.loads(f.read(n))
        for key,v in meta.items():
            if not key.startswith(prefix): continue
            idx,name=key[len(prefix):].split(".",1)
            i=int(idx)
            if i>=len(layers): continue
            assert source.file(key)==path and name not in layers[i]
            dtype={"BF16":torch.bfloat16,"F32":torch.float32}[v["dtype"]]
            a,b=v["data_offsets"]
            assert 0<=a<b<=path.stat().st_size-8-n and b-a==math.prod(v["shape"])*dtype.itemsize
            layers[i][name]=(path,8+n+a,b-a,sizes[i],dtype,v["shape"])
            sizes[i]+=(b-a+255)//256*256
    hosts=[torch.empty(max(sizes),dtype=torch.uint8,pin_memory=True) for _ in range(2)]
    views=[memoryview(h.numpy()) for h in hosts]
    devs=[alias(h) for h in hosts]
    def load(i):
        parts=[]
        for path,start,length,pos,_,_ in layers[i].values():
            for j in range(0,length,8<<20):
                parts.append(pool.submit(fill_part,path,views[i%2],pos+j,start+j,min(length-j,8<<20)))
        return parts
    def apply(self,i,module,device):
        nonlocal pending
        for job in pending: job.result()
        torch.cuda.current_stream(device).synchronize()
        pending=load(i+1) if i+1<len(layers) else []
        state={}
        for key in module.state_dict():
            _,_,length,pos,dtype,shape=layers[i][key]
            state[key]=devs[i%2][pos:pos+length].view(dtype).reshape(shape).bfloat16()
        module.load_state_dict(state,strict=True,assign=True)
    with ThreadPoolExecutor(workers) as pool,patch.object(text._Weights,'layer',apply):
        pending=load(0)
        try:
            return text.encode_text(root,prompt,device)
        finally:
            torch.cuda.synchronize()
