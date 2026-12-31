"""Build the registered double buffer concurrently with text encoding within the timed request."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack,contextmanager
import torch
import early,pools
class Slots:
    def __init__(self,files,stats):
        self.stats=stats
        self.stats.update(allocation='registered',overlap_text=True)
        self.ctx=ExitStack()
        self.worker=ThreadPoolExecutor(1)
        self.job=self.worker.submit(self.allocate,max(p.stat().st_size for p in files[1:])+65536)
        self.closed=False
    def allocate(self,size):
        torch.cuda.set_device(0)
        return self.ctx.enter_context(pools.storage(size,'registered',2,self.stats))
    def close(self):
        if not self.closed:
            self.worker.shutdown(wait=True)
            self.closed=True
            self.ctx.close()
    @contextmanager
    def io_stage(self,files,workers,stats):
        try:
            h,d=self.job.result()
            with early.runstage(files,workers,h,d,stats=stats):yield
        finally:
            self.close()
            self.job=None
