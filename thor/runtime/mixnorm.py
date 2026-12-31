"""Direct mHC mix writeback with explicit intermediate rounding before RMS."""
from functools import partial
from unittest.mock import patch
import torch,triton,triton.language as tl
from backend import stream
import inplace,sinkexact,qkv,mixedpost
@triton.jit
def _mix_scaled(S,Gate,W,Y,Eps:tl.constexpr):
    r=tl.program_id(0)
    c=tl.arange(0,8192)
    y=tl.full((8192,),0.,tl.float32)
    for i in tl.static_range(4):
        x=tl.load(S+(r*4+i)*6144+c,c<6144,0.).to(tl.float32)
        y+=x*tl.load(Gate+r*4+i).to(tl.float32)
    v=y.to(tl.bfloat16).to(tl.float32)
    w=tl.load(W+c,c<6144,0.).to(tl.float32)
    scaled=v*tl.rsqrt(tl.sum(v*v,axis=0)/6144.+Eps)*w
    tl.store(Y+r*6144+c,scaled,c<6144)
def pre(branch,s,sizes,kind,dest,norm):
    rows,n,c=s.shape
    assert n==4 and c==6144 and s.is_contiguous() and dest.is_contiguous()
    x=torch.empty((rows,n*c),device=s.device,dtype=torch.float32)
    inplace._norm[(rows,)](s,x,n*c,32768,num_warps=8)
    h=branch.proj(x,sizes)+branch.bias
    del x
    gate,post,res=h.split([n,n,n*n],dim=-1)
    m=torch.softmax(res.view(rows,n,n),dim=-1)+branch.EPS
    out=sinkexact.solve(m,torch.empty_like(m,dtype=s.dtype),branch.EPS,branch.SINKHORN_ITERS)
    g=torch.sigmoid(gate).to(s.dtype).contiguous()
    if norm is None:
        inplace._mix[(rows,c//512)](s,g,dest,c,512)
    else:
        assert norm.out_dtype in (None,torch.bfloat16)
        weights=norm.weight.view(-1,c)
        w=weights[0 if len(weights)==1 else kind]
        assert w.is_contiguous()
        _mix_scaled[(rows,)](s,g,w,dest,norm.eps,num_warps=8)
    return (2*torch.sigmoid(post)).to(s.dtype),out
def run_layer(path,i,hidden,rope,ctx,cfg,options,interrupt,cache,*,mode=2):
    with stream.safe_open(path,framework="pt",device="cpu") as f:
        with torch.device("meta"):
            layer=stream.m.TransformerLayer(cfg,i)
        stream._load(f,layer,f"block.layers.{i}.",hidden.device,cache)
        s=hidden.view(len(hidden),layer.n,-1)
        for att,branch in ((True,layer.mhc_attn),(False,layer.mhc_mlp)):
            interrupt()
            x=hidden.new_empty((len(s),cfg.hidden_size))
            post=hidden.new_empty(len(s),layer.n)
            res=hidden.new_empty(len(s),layer.n,layer.n)
            norm=(layer.attention.pre_norm if att else layer.mlp.pre_norm) if mode>int(att) else None
            for sl,kind,sizes in stream.chunks(ctx.sizes,options.token_chunk):
                post[sl],res[sl]=pre(branch,s[sl],sizes,kind,x[sl],norm)
            out=(stream._attention(layer.attention,x,rope,ctx,options) if att else stream._mlp(layer.mlp,x,ctx,options,interrupt))
            del x
            for sl,_,_ in stream.chunks(ctx.sizes,options.token_chunk):
                branch.post(s[sl],out[sl],post[sl],res[sl])
            del out,res,post
    return hidden
def configure(stack,a,mode=2):
    stack.enter_context(patch.object(stream,'run_layer',partial(run_layer,mode=mode)))
    if mode>=1:stack.enter_context(patch.object(mixedpost,'normalize',lambda *args:None))
    if mode>=2:stack.enter_context(patch.object(stream,'_attention',partial(qkv.attn,normalized=True)))
    return a
