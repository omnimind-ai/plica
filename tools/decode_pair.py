"""Lossless E2M1 pair conversion for stored expert weights on GB10."""
import triton
import triton.language as tl
import torch
from collections import defaultdict

@triton.jit
def _pair(P,S,G,Y,N:tl.constexpr,K2:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    r=i//K2
    c=(i%K2)//8
    cols:tl.constexpr=K2//8
    idx=(r//128)*(128*cols)+(c//4)*512+(r%32)*16+((r//32)%4)*4+c%4
    scale=tl.load(S+idx).to(tl.float32)*tl.load(G+r//N)
    byte=tl.load(P+i).to(tl.uint16)&255
    pair=tl.inline_asm_elementwise(
        asm="""{ .reg .b8 l, h;
            mov.b16 {l, h}, $1;
            cvt.rn.f16x2.e2m1x2 $0, l;
        }""", constraints="=r,h",args=[byte.to(tl.uint16)],dtype=tl.uint32,is_pure=True,pack=1)
    hi=(pair>>16).to(tl.uint16).to(tl.float16,bitcast=True).to(tl.float32)
    lo=pair.to(tl.uint16).to(tl.float16,bitcast=True).to(tl.float32)
    out=tl.interleave(hi*scale,lo*scale)
    j=tl.program_id(0)*(B*2)+tl.arange(0,B*2)
    tl.store(Y+j,out)

def decode(dst,codes,scales,g,b=1024):
    n,k2=codes.shape[-2:]
    assert codes.numel()*2==dst.numel()<2**31
    assert codes.numel()==scales.numel()*8==g.numel()*n*k2
    assert n%128==0 and k2%32==0 and codes.numel()%b==0
    assert scales.dtype==torch.float8_e4m3fn and dst.dtype==torch.bfloat16
    assert all(v.is_contiguous() for v in (dst,codes,scales,g))
    _pair[(codes.numel()//b,)](codes,scales,g,dst,n,k2,b,num_warps=4)

def compare():
    import stream,kernels
    from runtime import emit
    groups=defaultdict(list)
    blocks=(256,512,1024)
    def check(dst,codes,scales,g):
        shape=tuple(codes.shape)
        other=torch.empty_like(dst)
        def run(b):
            if not b:kernels.unpack_into(dst,codes,scales,g)
            else:decode(other,codes,scales,g,b)
        if not groups[shape]:
            run(0)
            for b in blocks:run(b)
        for b in (0,*blocks,*reversed(blocks),0):
            a,z=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            run(b)
            z.record()
            mismatch=torch.count_nonzero(dst.view(torch.int16)!=other.view(torch.int16)) if b else None
            groups[shape].append((b,a,z,mismatch))
    stream.decode_to=check
    def finish(i):
        torch.cuda.synchronize()
        for shape,records in groups.items():
            for b in (0,*blocks):
                sel=[r for r in records if r[0]==b]
                diff=sum(int(x) for _,_,_,x in sel if x is not None)
                emit('unpack_pair',i=i,shape=list(shape),block=b,different=diff,
                     ms=sum(a.elapsed_time(z) for _,a,z,_ in sel),n=len(sel))
        groups.clear()
    return finish

def compare_widths():
    """Measure subcalls on the same source and compare every BF16 bit."""
    import stream,math
    from runtime import emit
    original=stream.decode_to
    stream.decode_elements=512<<20
    groups=defaultdict(list)
    def split(dst,codes,scales,g,mb):
        n=math.prod(dst.shape[1:])
        tile=128 if dst.ndim==2 else 1
        step=max(1,(mb<<20)//(n*tile))*tile
        for i in range(0,len(dst),step):
            j=i+step
            original(dst[i:j],codes[i:j],scales[i:j],g if dst.ndim==2 else g[i:j])
    def check(dst,codes,scales,g):
        shape=tuple(codes.shape)
        if dst.numel()<=32<<20:
            return original(dst,codes,scales,g)
        # Reference generated before timing; no tensor allocations inside split.
        other=torch.empty_like(dst)
        split(dst,codes,scales,g,32)
        if not groups[shape]:
            for mb in (128,512):split(other,codes,scales,g,mb)
        for mb in (32,128,512,512,128,32):
            a,z=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            split(other,codes,scales,g,mb)
            z.record()
            different=torch.count_nonzero(dst.view(torch.int16)!=other.view(torch.int16))
            groups[shape].append((mb,a,z,different))
    stream.decode_to=check
    def finish(i):
        torch.cuda.synchronize()
        for shape,records in groups.items():
            for b in (32,128,512):
                sel=[r for r in records if r[0]==b]
                emit('unpack_pair',i=i,shape=list(shape),block=b,n=len(sel),
                     different=sum(int(x) for _,_,_,x in sel),
                     ms=sum(a.elapsed_time(z) for _,a,z,_ in sel))
        groups.clear()
    return finish
