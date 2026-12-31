"""Combine the MoE branch sums with mHC writeback. Retain both BF16 rounding points."""
import torch,triton
import triton.language as tl
import inplace,norm
from backend import stream
from unittest.mock import patch
@triton.jit
def _add_residual(S,Routed,Shared,Modality,Post,Res,Width:tl.constexpr,Block:tl.constexpr):
    row=tl.program_id(0)
    col=tl.program_id(1)*Block+tl.arange(0,Block)
    base=row*4*Width+col
    s0=tl.load(S+base).to(tl.float32)
    s1=tl.load(S+base+Width).to(tl.float32)
    s2=tl.load(S+base+2*Width).to(tl.float32)
    s3=tl.load(S+base+3*Width).to(tl.float32)
    j=row*Width+col
    routed=tl.load(Routed+j).to(tl.float32)
    shared=tl.load(Shared+j).to(tl.float32)
    modal=tl.load(Modality+j).to(tl.float32)
    t1=(shared+modal).to(tl.bfloat16).to(tl.float32)
    branch=(routed+t1).to(tl.bfloat16).to(tl.float32)
    for i in tl.static_range(4):
        coeff=Res+row*16+4*i
        t=tl.load(coeff).to(tl.float32)*s0+tl.load(coeff+1).to(tl.float32)*s1
        t+=tl.load(coeff+2).to(tl.float32)*s2
        t+=tl.load(coeff+3).to(tl.float32)*s3
        t+=tl.load(Post+row*4+i).to(tl.float32)*branch
        tl.store(S+base+i*Width,t)
class Parts:
    def __init__(self,*args):self.buffers=args
    def __getitem__(self,sl):return tuple(t[sl] for t in self.buffers)
def post(s,out,h_post,h_res):
    if not isinstance(out,tuple):return inplace.post(s,out,h_post,h_res)
    assert s.shape[1:]==(4,6144) and len(out)==3
    assert all(t.is_contiguous() and t.dtype==torch.bfloat16 for t in (s,*out,h_post,h_res))
    assert all(t.shape==(len(s),6144) for t in out)
    _add_residual[(len(s),12)](s,*out,h_post,h_res,6144,512)
    return s
def normalize(module,x,ctx,options,ip=True):
    for sl,kind,sizes in stream.chunks(ctx.sizes,options.token_chunk):
        layer=module.pre_norm
        if not ip or layer.out_dtype not in (None,torch.bfloat16):
            x[sl].copy_(layer(x[sl],sizes))
            continue
        weights=layer.weight.view(-1,6144)
        w=weights[0 if len(weights)==1 else kind]
        assert x.is_contiguous() and x.shape[1]==6144 and x.dtype==torch.bfloat16 and w.is_contiguous()
        norm._scaled[(len(x[sl]),)](x[sl],w,x[sl],layer.eps,num_warps=8)
def mlp(module,x,ctx,options,interrupt,ip=True):
    normalize(module,x,ctx,options,ip)
    if isinstance(module,stream.m.MLP):
        return stream._ffn(x,module.gate_up_proj,module.down_proj,ctx.sizes,options)
    routed=stream._experts(module.moe_mlp,module.split_linear(x,options.token_chunk),options,interrupt)
    routed=module.merge_linear(routed,options.token_chunk)
    shared=stream._ffn(x,module.shared_gate_up_proj,module.shared_down_proj,[len(x)],options)
    modal=stream._ffn(x,module.modality_gate_up_proj,module.modality_down_proj,ctx.sizes,options)
    return Parts(routed,shared,modal)
def configure(stack,a,ip=True):
    from functools import partial
    stack.enter_context(patch.object(stream,'_mlp',partial(mlp,ip=ip)))
    stack.enter_context(patch.object(stream.m.HyperConnection,'post',staticmethod(post)))
    return a
