"""Avoid a second BF16 copy for mapped, aligned projections."""
from backend import weights, stream
old=weights.Matrix.materialize
def projection(self,start,end,device):
    if self.bank or self.fmt!='nvfp4' or not self.parts[0].is_cuda or (end-start)*self.shape[-1]>=2**30:
        return old(self,start,end,device)
    assert start%128==0 and end%128==0
    return weights.unpack(self.fmt,self.read(start,end))

def project(self,x,step):
    w=self.weight_for(0,x.device)
    return stream.F.linear(stream.rotate(x) if self.matrix.rotated else x,w)
def install():
    weights.Matrix.materialize=projection
    stream.Projector.forward=project
