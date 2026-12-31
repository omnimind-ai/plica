"""Overlap registration of retained immutable weights with real Qwen text evaluation."""
from contextlib import contextmanager
import overlap,pagepool,early
class Slots(overlap.Slots):
    workers=8
    chunk=32
    blocks=False
    selected=(2,8,14,20,26,32)
    policy='auto'
    def allocate(self,size):
        counts=2+min(len(self.selected),max(0,(pagepool.available()-(32<<30))//size-2))
        self.held=self.selected[:counts-2]
        self.stats.update(page_mode=self.policy,total_slots=counts)
        return self.ctx.enter_context(pagepool.storage(size,self.policy,counts,self.stats))
    @contextmanager
    def io_stage(self,files,workers,stats):
        try:
            hh,dd=self.job.result()
            with early.runstage(files,self.workers,hh,dd,stats=stats,held=self.held,chunk=self.chunk,blocks=self.blocks):yield
        finally:
            self.close()
            self.job=None
