"""Read-only CUDA view of the page-aligned O_DIRECT buffer on a GB10 UMA host."""
import ctypes
import os
from runtime import t
from stream import Packed

library=ctypes.CDLL(os.environ.get('PLICA_CUDART', 'libcudart.so.13'))
library.cudaGetErrorString.restype=ctypes.c_char_p

def check(code):
    if code:
        raise RuntimeError((code,library.cudaGetErrorString(code).decode()))

class CudaView:
    def __init__(self,size,device_ptr):
        self.__cuda_array_interface__=dict(shape=(size,),typestr='|u1',data=(device_ptr,False),
                                           version=3,strides=None)

class Mapping:
    def __init__(self,buf):
        self.host=ctypes.addressof(ctypes.c_char.from_buffer(buf))
        self.size=len(buf)
        self.done=None
        assert self.host%4096==self.size%4096==0
        check(library.cudaHostRegister(ctypes.c_void_p(self.host),ctypes.c_size_t(self.size),2))
        try:
            device=ctypes.c_void_p()
            check(library.cudaHostGetDevicePointer(ctypes.byref(device),ctypes.c_void_p(self.host),0))
            self.gpu=t.as_tensor(CudaView(self.size,device.value),device='cuda')
            assert self.gpu.data_ptr()==device.value and self.gpu.numel()==self.size
        except Exception:
            check(library.cudaHostUnregister(ctypes.c_void_p(self.host)))
            raise

    def record(self):
        self.done=t.cuda.Event()
        self.done.record()

    def wait(self):
        if self.done is not None:
            self.done.synchronize()
            self.done=None

    def close(self):
        self.wait()
        del self.gpu
        check(library.cudaHostUnregister(ctypes.c_void_p(self.host)))

class MappedPacked(Packed):
    def __init__(self,path,mapping):
        super().__init__(path)
        self.gpu=mapping.gpu
        self.address=mapping.host
    def tensor(self,key,i=0,j=None,dev=True):
        v=super().tensor(key,i,j,dev=False)
        if not dev:return v
        offset=v.data_ptr()-self.address
        size=v.element_size()*v.numel()
        assert 0<=offset<=self.gpu.numel()-size
        view=self.gpu.narrow(0,offset,size).view(v.dtype).view(v.shape)
        # Only NVFP4 source arrays expire as soon as the decoder has run.
        # Ordinary parameters live through this layer and must own their data.
        if key.endswith(('.weight_scale','.weight_scale_2')) or (
                key.endswith('.weight') and key[:-7]+'.comfy_quant' in self.meta):
            return view
        return view.clone()
