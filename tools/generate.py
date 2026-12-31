"""Single-rank MAGI-2 T2V. All mandatory model swaps and streaming loads are timed."""
from runtime import *
from stream import load_layer
from inference.pipeline import pipeline as pipe
from inference.model.text_encoder import JointTextEncoder
import numpy as np
import soundfile as sf
from datetime import datetime,timezone
import hashlib, dataclasses

def stamp():
    return datetime.now(timezone.utc).isoformat()

def check_files(manifest,where):
    entries=json.loads((ROOT/manifest).read_text())
    if not where.issubset({item['group'] for item in entries}):
        raise ValueError(f'incomplete manifest: {manifest}')
    for item in entries:
        if item['group'] not in where: continue
        f=W/item['group']/item['file']
        if not f.is_file() or f.stat().st_size!=item['size']:
            raise FileNotFoundError(str(f))

def move_encoder(encoder):
    # HF memory mapped tensors are CPU backed. Release the host references
    # while moving layer by layer. No second model copy survives the move.
    encoder._host.clear()
    def transfer(v):
        if v.device.type=='cuda':return v
        return v.contiguous().clone().to('cuda')
    encoder.model._apply(transfer)
    encoder.offload=False

def encode(prompt):
    encoder=JointTextEncoder(str(W/'text_encoder'),t.device('cuda'),offload=True)
    move_encoder(encoder)
    features=encoder.encode(prompt,[])
    del encoder
    empty()
    return features

class StreamedPipeline(pipe.Magi2Pipeline):
    def __init__(self):
        self.config=C
        self.ec=C.evaluation_config
        self.device=t.device('cuda')
        self.model=make_model()
        main=pipe.parallel.is_main()
        for part in ('pre_adapter','post_adapter'):
            if main:
                module=load_section(self.model,part)
            else:
                module=self.model.get_submodule(part).to_empty(device='cuda')
            if pipe.parallel.world_size()>1:
                for value in module.state_dict().values():
                    t.distributed.broadcast(value,0)
        # to_empty also replaces the non-persistent Fourier bands on the peer.
        self.model.reset_buffers()
        if main:
            self.turbo_vae=pipe.get_turbo_vaed(str(W/'turbo_vae'),self.device,t.bfloat16)
            self.audio_vae=pipe.AudioVAE(str(W/'ear_vae'),str(W/'base/audio_latent_stats.safetensors'),self.device)
        self.layers=0
        self.timings={}
        self.ledger=[]
        self.active=set()
        self.install()
    def install(self):
        for i,module in enumerate(self.model.block.layers):
            module.register_forward_pre_hook(lambda m,args,i=i:self.enter(i,m))
            module.register_forward_hook(lambda m,args,out,i=i:self.leave(i,m))
    def enter(self,i,layer):
        if i==0:self.step_t0=time.perf_counter()
        start=time.perf_counter()
        _,stats=load_layer(self.model,i)
        self.active.add(i)
        self.ledger.append(dict(index=i,step=self.layers//40+1,**stats,load_including_wait=time.perf_counter()-start))
        self.layer_start=time.perf_counter()
    def leave(self,i,layer):
        self.ledger[-1]['cpu_forward_s']=time.perf_counter()-self.layer_start
        layer.to('meta')
        self.active.remove(i)
        self.layers+=1
        if i==39:
            t.cuda.synchronize()
            emit('step',step=self.layers//40,seconds=time.perf_counter()-self.step_t0,utc=stamp())
            with open('stream.jsonl','a') as out:
                for item in self.ledger: print(json.dumps(item),file=out)
            self.ledger.clear()
    def _encode_conditions(self,req,width,height):
        assert not req.image and not req.reference_groups and not req.enhance_prompt
        text=run('prompt_with_swaps',lambda:encode(req.prompt))
        if text.shape[1]!=5120:raise ValueError('text dim mismatch')
        emit('prompt',tokens=len(text),sha256=hashlib.sha256(text.view(t.uint8).numpy()).hexdigest())
        self.denoise_start=time.perf_counter()
        return dict(text=text,first_frame=None,ref_audios=[],ref_images=[],ref_videos=[],audio_parents=[])
    def _decode_video(self,latent,tail):
        t.cuda.synchronize()
        emit('sampler',seconds=time.perf_counter()-self.denoise_start,layers=self.layers)
        self.video_latent=latent.detach().cpu()
        start=time.perf_counter()
        result=super()._decode_video(latent,tail)
        emit('video_decode',seconds=time.perf_counter()-start,shape=list(result.shape))
        return result
    def _decode_audio(self,latent):
        self.audio_latent=latent.detach().cpu()
        start=time.perf_counter()
        with t.backends.cudnn.flags(enabled=True,benchmark=False,deterministic=True):
            y=super()._decode_audio(latent)
        emit('audio_decode',seconds=time.perf_counter()-start,shape=list(y.shape))
        return y

def request():
    sample=int(os.getenv('SAMPLE','0'))
    return pipe.Request(prompt=json.loads((ROOT/'samples.json').read_text())[sample],
        seconds=float(os.getenv('SECONDS_REQUEST','5')),resolution=os.getenv('RESOLUTION','540p'),
        fps=float(os.getenv('FPS','12.5')),enhance_prompt=False,seed=42)

@t.no_grad()
def generate():
    check_files('aux.json',{'text_encoder','base','turbo_vae','ear_vae'})
    check_files('nvfp4.json',{'nvfp4'})
    t.manual_seed(42)
    req=request()
    emit('request',torch=t.__version__,cuda=t.version.cuda,utc=stamp(),**dataclasses.asdict(req))
    runner=StreamedPipeline()
    empty()
    t.cuda.synchronize()
    emit('ready',utc=stamp())
    start=time.perf_counter()
    frames,wav=runner.generate(req)
    save_result(runner,req,frames,wav,start)
    emit('end')

def save_result(runner,req,frames,wav,start):
    save_start=time.perf_counter()
    pipe.save_video('output.mp4',frames,req.fps,wav,44100)
    sf.write('original.wav',wav,44100,subtype='FLOAT')
    t.cuda.synchronize()
    stop=time.perf_counter()
    emit('generated',utc=stamp(),save_s=stop-save_start,total_s=stop-start,layers=runner.layers,
         audio_finite=bool(np.isfinite(wav).all()),frames_sha256=hashlib.sha256(frames.tobytes()).hexdigest())
    assert not runner.active and runner.layers==640 and np.isfinite(wav).all()
    t.save((runner.video_latent,runner.audio_latent),'latents.pt')
    np.save('frames.npy',frames)
if __name__=='__main__':
    generate()
