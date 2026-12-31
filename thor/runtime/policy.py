"""MAGI-2 adapter. Magnitude-ratio and time-distance policies follow cited Wan algorithms (see ../docs/SOURCES.md)."""
import json
from pathlib import Path

def l1(a,b):
    return ((a-b).abs().sum()/b.abs().sum().clamp_min(1e-12)).item()
class State:
    def __init__(self,name,stats):
        self.name=name
        self.stats=stats
        self.events=stats['decisions']=[]
        self.ratio=1.
        self.err=self.repeat=0
        self.resid=self.inp=self.last_time=None
        self.config=json.loads(Path(__file__).with_name('presets.json').read_text())[name]
        self.method=self.config['method']
        stats.update(evaluated_steps=0,skipped_steps=[],policy=self.config)
    def begin(self,hidden,times):
        i=len(self.events)
        # The text length varies with the prompt. Each run must keep its own shape.
        if i >= 16 or hidden.ndim != 2 or hidden.shape[1] != 24576 or not hidden.is_contiguous():
            raise ValueError("Expected a contiguous MAGI-2 state [tokens, 24576] for up to 16 steps")
        if self.resid is not None and self.resid.shape != hidden.shape:
            raise ValueError("MAGI-2 token count changed within a cache run")
        record={'step':i+1}
        self.events.append(record)
        cfg=self.config
        skip=False
        if self.method=='tea':
            cur=times.float()
            if i:record['time_l1']=l1(cur,self.last_time)
            self.last_time=cur
        if cfg.get('first',16)<=i<16-cfg.get('last',0) and self.resid is not None:
            if self.method=='mag':
                self.ratio*=cfg['ratios'][i]
                self.err+=abs(1.-self.ratio)
            elif self.method=='tea':
                x=record['time_l1']
                self.err+=max(0.,sum(c*x**p for p,c in enumerate(cfg['coeffs'])))
            else:raise ValueError(self.method)
            record.update(score=self.err)
            skip=self.err<cfg['threshold'] and self.repeat<cfg['max_skip']
        record['skip']=skip
        if skip:
            self.repeat+=1
            self.stats['skipped_steps'].append(i+1)
            hidden.copy_(hidden.float().add_(self.resid))
        else:
            self.repeat=0
            self.ratio=1.
            self.err=0.
            self.stats['evaluated_steps']+=1
            self.inp=hidden.clone()
        return skip
    def end(self,hidden):
        cur=hidden.float().sub_(self.inp)
        self.inp=None
        self.resid=cur
