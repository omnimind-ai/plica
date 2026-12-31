import time
entered=time.perf_counter()
import json,sys,threading,traceback,resource
from pathlib import Path
from fractions import Fraction
output=Path(sys.argv[1])
stats=json.loads((output/'result.json').read_text())
started=stats.pop('started')
ready=stats.pop('ready')
sampled=stats.pop('sampled')
width=int(stats.get('width',896))
height=int(stats.get('height',512))
models_dir=Path(stats.get('models_dir',str(Path.home()/'models')))
routes=stats['routes']
stop=threading.Event()
def write_result():
    (output/'result.json').write_text(json.dumps(stats,indent=2))
def sample_ram():
    while True:
        values = {line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:', 'MemTotal:'))}
        used = (values['MemTotal'] - values['MemAvailable']) / 2**20
        stats.setdefault('initial_system_used_gib',used)
        stats['peak_system_used_gib'] = max(used, stats.get('peak_system_used_gib',0))
        if stop.wait(0.2):
            return

def save_video(frames):
    path = output / 'silent.mp4'
    with av.open(str(path),'w') as container:
        stream = container.add_stream('libx264',rate=Fraction(25,2))
        stream.width, stream.height = width,height
        stream.pix_fmt = 'yuv420p'
        for tensor in frames:
            import numpy as np
            pixels = np.rint(tensor.numpy()*np.float32(255)).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels,format='rgb24')
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    stats.update(mp4_write_s=time.perf_counter()-decoded-stats['finite_check_s'])
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        count = sum(1 for _ in container.decode(video=0))
        stats.update(actual_width=stream.width,actual_height=stream.height,actual_frames=count,
                     actual_fps=float(stream.average_rate),output_s=float(stream.duration*stream.time_base),
                     audio_tracks=len(container.streams.audio))
        assert (stream.width,stream.height,count)==(width,height,len(frames))
        assert stream.average_rate == Fraction(25,2) and not container.streams.audio


monitor=threading.Thread(target=sample_ram)
monitor.start()
try:
    import av,torch
    from backend.media import decode_video
    torch.set_num_threads(4)
    torch.cuda.init()
    video=torch.load(output/'video.pt',map_location='cpu',weights_only=True)
    assert tuple(video.shape)==(48,17,32,56)
    stats.update(handoff_s=entered-sampled,decoder_startup_s=time.perf_counter()-entered)
    frames=decode_video(models_dir/'turbo_vae',video,12.5,torch.device('cuda:0'))
    torch.cuda.synchronize()
    decoded = time.perf_counter()
    stats.update(decode_s=decoded-sampled,generation_s=decoded-ready,stage='export')
    import numpy as np
    for frame in frames:
        if not np.isfinite(frame.numpy()).all():
            raise FloatingPointError('Non-finite pixels')
    stats.update(finite_check_s=time.perf_counter()-decoded)
    save_video(frames)
    stats.update(export_verify_s=time.perf_counter()-decoded,status='ok',stage='complete')
except Exception as error:
    stats.update(status='failed',error=str(error))
    traceback.print_exc()
    raise
finally:
    stop.set()
    monitor.join()
    stats.update(total_s=time.perf_counter()-started,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    if 'torch' in globals() and torch.cuda.is_initialized():
        stats.update(peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                     peak_cuda_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    stats['decoder_peak_cuda']=stats.get('peak_cuda_allocated_gib',0)
    stats['peak_cuda_allocated_gib']=max(stats['dit_peak_cuda'],stats['decoder_peak_cuda'])
    stats['peak_cuda_reserved_gib']=max(stats['dit_reserved'],stats.get('peak_cuda_reserved_gib',0))
    io = dict(line.split(': ') for line in Path('/proc/self/io').read_text().splitlines())
    stats['process_read_bytes'] = int(io['read_bytes'])
    write_result()
    print(output,stats)
