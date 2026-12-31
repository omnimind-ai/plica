"""Use existing mapped CUDA aliases for small parameter reads, preserving the original module loader."""
import torch
from backend import stream
original=stream._load
class Alias:
    def __init__(self,handle,cache):
        self.handle,self.cache=handle,cache
    def keys(self):return self.handle.keys()
    def get_tensor(self,name):return self.cache.get(self.handle,name)
def load(handle,module,prefix,device,cache=None):
    if cache is not None and hasattr(cache,'dev'):
        handle=Alias(handle,cache)
    return original(handle,module,prefix,device,cache)
