"""Explicit opt-in flags. The original reference remains available without changes."""
from generate import *
from inference.model import magi2 as magi
import generate as gen
import stream
import kernels
import routed

reference_linear=magi.GroupedLinear.forward
reference_attention=magi.Attention.forward
reference_rms=magi.RMSNorm.forward
reference_shared=magi.swiglu7
reference_activation=magi.swiglu7_pair
reference_decode=stream.decode_to
reference_post=magi.HyperConnection.post
reference_pre=magi.HyperConnection.pre
reference_experts=magi.MultiHeadMoE._experts
reference_inner=routed.apply_experts
reference_norm4=kernels.norm4

def routed_activation(g,u):
    if (g.dtype==u.dtype==t.bfloat16 and g.is_contiguous() and u.is_contiguous()
            and g.ndim==2 and g.shape[1]==2048):
        return kernels.activation(g,u)
    return reference_activation(g,u)

def pre4(self,s,ctx):
    rows,n,_=s.shape
    h=self.proj(kernels.norm4(s),ctx.sizes)+self.bias
    pre,post,res=h.split([n,n,n*n],dim=-1)
    m=t.softmax(res.view(rows,n,n),dim=-1)+self.EPS
    for _ in range(self.SINKHORN_ITERS):
        m=m/(m.sum(dim=-2,keepdim=True)+self.EPS)
        m=m/(m.sum(dim=-1,keepdim=True)+self.EPS)
    mixed=kernels.mix4(s,t.sigmoid(pre).to(s.dtype))
    return (2*t.sigmoid(post)).to(s.dtype),m.to(s.dtype),mixed

def split_projection(self,x,sizes=None):
    if (self.out_features!=24 or self.in_features!=24576 or x.shape[0]!=15384
            or (self.num_modality!=1 and sizes[0]!=len(x))):
        return reference_linear(self,x,sizes)
    assert x.dtype==self.weight.dtype==t.float32
    w=self.weight[:24].t()
    return t.cat([chunk@w for chunk in x.split(8192)])

def pre_rms(self,x,sizes):
    if x.ndim==2 and x.shape[1]==6144 and self.out_dtype is None and x.dtype==t.bfloat16:
        return kernels.rms6144(x,self.weight,sizes,self.eps)
    return reference_rms(self,x,sizes)

def shared_activation(x):
    if x.dtype==t.bfloat16 and x.is_contiguous() and x.ndim==2 and x.size(1) in (4096,32768):
        return kernels.pair(x)
    return reference_shared(x)

def configure(flags):
    kernels.norm4=reference_norm4
    if 'cudanorm' in flags:
        import norm_rows
        kernels.norm4=norm_rows.apply
    magi.RMSNorm.forward=pre_rms if 'pre6144' in flags else reference_rms
    magi.swiglu7=shared_activation if 'shared' in flags else reference_shared
    if 'fusedattn' in flags and magi.parallel.world_size()==2:
        import attn_pack
        magi.Attention.forward=attn_pack.forward
    else:
        magi.Attention.forward=reference_attention
    magi.GroupedLinear.forward=split_projection if 'split8192' in flags else reference_linear
    routed.apply_experts=routed.joined_experts if 'joint' in flags else reference_inner
    if 'tiled' in flags:
        import grouped
        routed.apply_experts=grouped.tiled
        if 'tile1024' in flags:
            from functools import partial
            routed.apply_experts=partial(grouped.bounded,limit=1024,fuse='fusegate' in flags)
    magi.MultiHeadMoE._experts=routed.ordered_experts if 'ordered' in flags else reference_experts
    if 'batchrows' in flags:
        assert 'ordered' in flags
        def batchrows(m,x,p,ids):
            return routed.ordered_experts(m,x,p,ids,expand=True,batch=True)
        magi.MultiHeadMoE._experts=batchrows
    magi.HyperConnection.pre=pre4 if 'pre' in flags else reference_pre
    magi.HyperConnection.post=staticmethod(kernels.post if 'post' in flags else reference_post)
    if 'stage' in flags:
        from direct import StagedLoader
        gen.load_layer=StagedLoader(flags=flags)
    else:
        gen.load_layer=stream.load_layer
    stream.decode_to=kernels.unpack_into if 'decode' in flags else reference_decode
    stream.decode_elements=32<<20
    if 'wide' in flags:
        assert 'mapped' in flags
        stream.decode_elements=512<<20
    if 'pairdecode' in flags:
        assert 'decode' in flags
        import decode_pair
        stream.decode_to=decode_pair.decode
    magi.swiglu7_pair=routed_activation if 'act' in flags else reference_activation
    if any(f in flags for f in ('unpack_cs','rms_cu','rot_cu','qkv_pack','mhc1','mhc_fast1','route_cu','gmoe8','fast_te','fast_vae')):
        import lossless_ext
        lossless_ext.install(flags)
    if any(f in flags for f in ('fp8_dense','fp8_moe','w4a8_moe','fp8_attn')):
        import tc_ext
        tc_ext.install(flags)

if __name__=='__main__':
    emit("features",enabled=os.environ["FEATURES"])
    configure(os.environ['FEATURES'].split(','))
    try:
        gen.generate()
    finally:
        if hasattr(gen.load_layer,'close'):gen.load_layer.close()
