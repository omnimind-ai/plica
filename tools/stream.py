"""Bounded, synchronous layer loader for MAGI-2 BF16 and NVFP4."""
import math
from functools import lru_cache
from runtime import *

decode_elements=32<<20

@lru_cache(maxsize=1)
def codebook():
    pos=t.tensor([0,.5,1,1.5,2,3,4,6],device='cuda')
    return t.cat((pos,-pos))

def unpack(packed,scales,global_scale):
    """HF NVFP4, even values in high nibble, independent 128x4 scale tiles."""
    n,k2=packed.shape[-2:]
    rows,cols=scales.shape[-2:]
    batch=packed.numel()//(n*k2)
    assert n%128==0 and rows==n and cols==k2//8 and cols%4==0
    s=scales.view(t.uint8).view(batch,n//128,cols//4,32,4,4)
    s=s.permute(0,1,4,3,2,5).reshape(batch,n,cols).view(t.float8_e4m3fn)
    scale=s.float()*global_scale.reshape(-1,1,1)
    flat=packed.view(batch,n,cols,8)
    idx=t.stack((flat>>4,flat&15),dim=-1).reshape(batch,n,cols,16)
    decoded=t.nn.functional.embedding(idx.int(),codebook()[:,None]).squeeze(-1)
    return (decoded*scale[...,None]).bfloat16().view(*packed.shape[:-1],2*k2)

def decode_to(dst,codes,scales,g):
    dst.copy_(unpack(codes,scales,g))

class Packed:
    """Read a shard with explicit bounded copies. Names are checked against the pinned official index."""
    def __init__(self,path):
        self.f=path.open('rb',buffering=0)
        n=int.from_bytes(self.f.read(8),'little')
        if n>16<<20: raise ValueError('oversized header')
        self.data=8+n
        self.meta=json.loads(self.f.read(n))
        self.staged=None
        self.total=0
        self.end=path.stat().st_size
        self.io=self.device_time=0.
    def tensor(self,key,i=0,j=None,dev=True):
        m=self.meta[key]
        dims=m['shape'] or [1]
        dt={'BF16':t.bfloat16,'F32':t.float32,'I8':t.int8,'U8':t.uint8,'F8_E4M3':t.float8_e4m3fn}[m['dtype']]
        first,last=m['data_offsets']
        step=math.prod(dims[1:])*dt.itemsize
        if j is None:j=dims[0]
        if not (0<=first<last<=self.end-self.data and last-first==dims[0]*step and 0<=i<j<=dims[0]):
            raise ValueError(key)
        shape=(j-i,*dims[1:])
        if self.staged is not None:
            pos=self.data+first+i*step
            result=t.frombuffer(self.staged,dtype=dt,count=math.prod(shape),offset=pos).view(shape)
            self.total+=result.numel()*dt.itemsize
            if not dev:return result
            st=time.perf_counter()
            gpu=result.cuda()
            self.device_time+=time.perf_counter()-st
            return gpu
        result=t.empty(shape,dtype=dt,device='cpu')
        buf=memoryview(result.view(t.uint8).numpy()).cast('B')
        self.f.seek(self.data+first+i*step)
        st=time.perf_counter()
        pos=0
        while pos<len(buf):
            n=self.f.readinto(buf[pos:])
            if not n: raise EOFError(key)
            pos+=n
        self.io+=time.perf_counter()-st
        self.total+=pos
        if not dev:return result
        st=time.perf_counter()
        gpu=result.cuda()
        self.device_time+=time.perf_counter()-st
        return gpu
    def build(self,key,ref,bits):
        prefix=key.removesuffix('.weight')
        cfg=prefix+'.comfy_quant'
        if not bits or cfg not in self.meta:
            dst=self.tensor(key)
            if dst.shape!=ref.shape or dst.dtype!=ref.dtype:
                raise ValueError(key)
            return dst
        info=json.loads(bytes(self.tensor(cfg,dev=False).reshape(-1).tolist()))
        if info['format']!='nvfp4' or ref.dtype!=t.bfloat16:
            raise ValueError(info)
        dst=t.empty_like(ref,device='cuda')
        unit=math.prod(ref.shape[1:])
        tile=128 if ref.ndim==2 else 1
        step=max(1,decode_elements//(unit*tile))*tile
        global_scale=self.tensor(prefix+'.weight_scale_2').view(-1)
        assert global_scale.numel()==(1 if ref.ndim==2 else ref.shape[0])
        for i in range(0,ref.shape[0],step):
            j=min(ref.shape[0],i+step)
            codes=self.tensor(prefix+'.weight',i,j)
            scales=self.tensor(prefix+'.weight_scale',i,j)
            if codes.dtype!=t.uint8 or codes.numel()*2!=(j-i)*unit:
                raise ValueError(f'bad packed geometry for {key}')
            g=global_scale if ref.ndim==2 else global_scale[i:j]
            decode_to(dst[i:j],codes,scales,g)
        return dst

def load_layer(model,index,group='nvfp4',staged=None):
    key=f'block.layers.{index}'
    layer=model.get_submodule(key)
    refs=layer.state_dict()
    paths={INDEX[key+'.'+name] for name in refs}
    assert len(paths)==1
    src=Packed(W/group/paths.pop())
    src.staged=staged
    try:
        w={name:src.build(key+'.'+name,ref,{'base':0,'nvfp4':4}[group])
           for name,ref in refs.items()}
        layer.load_state_dict(w,assign=True,strict=True)
    finally:
        src.f.close()
    return layer,dict(io=src.io,h2d_and_wait=src.device_time,bytes=src.total)
