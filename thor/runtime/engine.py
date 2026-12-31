"""Two-stage MAGI-2 NVFP4 T2V runner for Jetson AGX Thor (T5000 / SM110)."""
import os
import time
started = time.perf_counter()
import argparse
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
import json
import logging
from pathlib import Path
import resource
import threading
import traceback

parser = argparse.ArgumentParser()
parser.add_argument('label')
parser.add_argument('--cache',default='none')
parser.add_argument('--models-dir',default=os.environ.get('PLICA_MODELS_DIR',str(Path.home()/'models')))
parser.add_argument('--output-dir',default=os.environ.get('PLICA_OUTPUT_DIR',str(Path(__file__).resolve().parent.parent/'runs')))
parser.add_argument('--prompt',default='A red leaf drifts slowly down in front of a gray wall. Static camera. Silence.')
parser.add_argument('--seed',type=int,default=7)
parser.add_argument('--prefix-steps',type=int,choices=range(0,16),default=0)
parser.add_argument('--variant',default='tuned+groupmm+downvec+sinkexact+qkv+gk+mixedpost+taker+largeproj+mixmlp+routepack+bytesort+rawbank4wide',choices=['tuned+groupmm+downvec+sinkexact+qkv+gk+mixedpost+taker+largeproj+mixmlp+routepack+bytesort+rawbank4wide'])
parser.set_defaults(backend='stable',map_params=True)
parser.set_defaults(resolution='540p',seconds=5,steps=16,batch=64,chunk=4096,loader='mapped',text_pipe=True,expert=True,direct=True,scaled=True)
args = parser.parse_args()
assert 0<=args.prefix_steps<args.steps
class PrefixComplete(Exception): pass
width, height = {'540p':(896,512),'720p':(1280,720)}[args.resolution]
models = Path(args.models_dir).expanduser().resolve()
root = models / 'MAGI-2-NVFP4'
assert args.label.isidentifier() and args.label.isascii()
output = Path(args.output_dir).expanduser().resolve()/args.label
output.mkdir(parents=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
# An arbitrary cwd may contain metadata for an unrelated model.
revision = '9987fde3eb6b77e35174e0821530b846ce5a23ee'
stats = dict(vars(args), models_dir=str(models), width=width, height=height,
             model='mesmertech/MAGI-2-NVFP4', revision=revision, revision_source="expected, not verified",
             status='running', requested_fps=12.5)
routes = Counter()
stop = threading.Event()

def sample_ram():
    while True:
        values = {line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:', 'MemTotal:'))}
        used = (values['MemTotal'] - values['MemAvailable']) / 2**20
        stats.setdefault('initial_system_used_gib',used)
        stats['peak_system_used_gib'] = max(used, stats.get('peak_system_used_gib',0))
        if stop.wait(0.2):
            return

def observe(module, name):
    original = getattr(module,name)
    def call(*values, **kwargs):
        result = original(*values, **kwargs)
        if name == '_fused':
            if result:
                routes[str(values[5])] += 1
        elif name == 'fast_unpack':
            routes['unpack_' + values[0] + ('_portable' if result is None else '_triton')] += 1
        else:
            routes[module.__name__ + '.' + name] += 1
        return result
    setattr(module,name,call)

def write_result():
    stats['routes'] = dict(routes)
    import sys
    if 'tuned' in sys.modules:stats['plans_used']=dict(sys.modules['tuned'].calls)
    (output/'result.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')

def progress(done,total):
    if done == 1 or done % 5 == 0:
        logging.info('Layer %d/%d elapsed %.2fs',done,total,time.perf_counter()-started)
        stats['completed_layers'] = done
        write_result()

monitor = threading.Thread(target=sample_ram)
monitor.start()
preallocated=None
try:
    stats['stage'] = 'init'
    import torch, av
    from backend import attention, grouped, weights
    from backend.text import encode_text
    if args.text_pipe:
        from textpipe import encode_text
    from backend.sampler import sample, Sequence
    from backend import stream
    if args.cache == 'none':
        stream.controller = None
    else:
        import policy
        stream.controller = policy.State(args.cache, stats)
    original=Sequence.forward
    def track(seq,*a,**kw):
        if args.prefix_steps and len(stats.get('step_times_s',[]))==args.prefix_steps:
            raise PrefixComplete
        torch.cuda.synchronize()
        tick=time.perf_counter()
        result=original(seq,*a,**kw)
        torch.cuda.synchronize()
        stats.setdefault('step_times_s',[]).append(time.perf_counter()-tick)
        stats.setdefault('step_read_bytes_cumulative',[]).append(int(dict(l.split(': ') for l in Path('/proc/self/io').read_text().splitlines())['read_bytes']))
        if args.prefix_steps:
            import hashlib
            stats.setdefault('prediction_sha256',[]).append([hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest() for t in result])
        return result
    Sequence.forward=track
    from backend.media import decode_video
    for module, name in [(attention,'_fused'),(attention,'_tiled'),(grouped,'_fast'),(grouped,'_portable'),(weights,'fast_unpack')]:
        observe(module,name)
    device = torch.device('cuda:0')
    torch.cuda.init()
    from backend import stream
    import fuse, inplace, kernels
    files=weights.inspect_checkpoint(root)
    swap=weights.Swap(experts_per_batch=args.batch,token_chunk=args.chunk,prefetch=args.loader=='pinned')
    from mapped import stage
    kernels.install()
    if args.map_params:
        import parammap
        stream._load=parammap.load
    stream.m.HyperConnection.pre=inplace.pre
    stream.m.HyperConnection.post=staticmethod(inplace.post)
    stream._attention=fuse.attn
    if args.direct:
        assert args.loader=='mapped'
        import direct
        direct.install()
    if args.scaled:
        import norm
        stream.m.RMSNorm.forward=norm.fused
    if args.expert:
        import importlib
        impl=importlib.import_module('expert' if args.backend=='original' else args.backend)
        stream._heads=impl.heads
        if args.backend!='original':
            import fastglu,top8
            observe(top8,'select')
            observe(fastglu.Gate,'__call__')
    observe(torch.nn.functional,'grouped_mm')
    stats.update(attention='aten cuDNN GQA + fused RMS RoPE and sink gate',workers=8,
                 memory_note='CUDA allocated excludes mapped pinned host buffers')
    stats.update(torch=torch.__version__,device=torch.cuda.get_device_name(),swap=asdict(swap))
    torch.cuda.synchronize()
    ready = time.perf_counter()
    stats.update(cold_start_s=ready-started,stage='text')
    ahead=next((n for n in args.variant.split('+') if n in ('overlap','prehold','prebase','premax','prewide','wideauto','widebase','widemax','widegate','widefront','widetail','drain','hostbank','filebank','lazybank','stripe','nostop','stripelong','rawbank','rawbank4','rawbank8','rawbankzero','rawbank4wide','rawbank6wide')),None)
    if ahead:
        from importlib import import_module
        preallocated=import_module(ahead).Slots(files,stats.setdefault('read_profile',{}))
        preallocated.last_step=args.prefix_steps or args.steps
    text = encode_text(models/'text_encoder',stats['prompt'],device)
    torch.cuda.synchronize()
    encoded = time.perf_counter()
    stats.update(text_s=encoded-ready,text_tokens=len(text),stage='sample')
    from contextlib import ExitStack
    from importlib import import_module
    import groupheads
    observe(groupheads,'route')
    with ExitStack() as stack:
        for name in args.variant.split('+'):
            mod=preallocated if name==ahead else import_module(name)
            if hasattr(mod,'io_stage'):
                from functools import partial
                stage=partial(mod.io_stage,stats=stats.setdefault('read_profile',{}))
            if name=='gk':
                import tiles
                observe(tiles.Gate,'__call__')
            if hasattr(mod,'heads'):stream._heads=mod.heads
            if hasattr(mod,'configure'):mod.configure(stack,None)
        observe(groupheads,'lower')
        observe(stream,'_attention')
        stack.enter_context(stage(files,8))
        if 'read_profile' in stats:stats['workers']=stats['read_profile']['workers']
        stats['buffer_init_s']=time.perf_counter()-encoded
        video,_ = sample(root,swap,text,width,height,args.seconds,12.5,args.steps,args.seed,device,progress=progress)
    torch.cuda.synchronize()
    sampled = time.perf_counter()
    stats.update(denoise_s=sampled-encoded,stage='decode')
    import sys
    if args.cache == 'none':
        actual = args.steps
        assert stats['completed_layers'] == 40 * actual and len(stats['step_times_s']) == actual
    else:
        actual = stats['evaluated_steps']
        assert actual + len(stats['skipped_steps']) == args.steps and len(stats['decisions']) == args.steps
        assert stats['completed_layers'] == 40 * actual and len(stats['step_times_s']) == args.steps
    assert routes['backend.stream._attention'] == 40 * actual
    assert routes['top8.select'] + 16 * routes['groupheads.route'] == 576 * actual
    downcalls = routes['groupheads.lower'] or routes['torch.nn.functional.grouped_mm']
    assert routes['Gate.__call__'] == downcalls == 4608 * actual * 32 // args.batch
    torch.save(video,output/'video.pt')
    stats.update(ready=ready,started=started,sampled=sampled,dit_peak_cuda=torch.cuda.max_memory_allocated()/2**30,dit_reserved=torch.cuda.max_memory_reserved()/2**30)
    stop.set()
    monitor.join()
    write_result()
    os.execv(sys.executable,[sys.executable,'-u',str(Path(__file__).with_name('finish.py')),str(output)])
except PrefixComplete:
    if args.cache == 'none':
        assert stats['completed_layers'] == 40 * args.prefix_steps
    else:
        assert stats['completed_layers'] == 40 * stats['evaluated_steps'] and len(stats['decisions']) == args.prefix_steps
    stats.update(status="prefix_ok",stage="prefix_complete",prefix_elapsed_s=time.perf_counter()-ready)
except Exception as error:
    stats.update(status='failed',error=str(error))
    traceback.print_exc()
    raise
finally:
    if preallocated is not None:preallocated.close()
    stop.set()
    monitor.join()
    stats.update(total_s=time.perf_counter()-started,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    if 'torch' in globals() and torch.cuda.is_initialized():
        stats.update(peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                     peak_cuda_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    io = dict(line.split(': ') for line in Path('/proc/self/io').read_text().splitlines())
    stats['process_read_bytes'] = int(io['read_bytes'])
    write_result()
    print(output,stats)
