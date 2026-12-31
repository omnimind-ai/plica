"""Retire a retained slot only after its last synchronization, before VAE."""
from contextlib import contextmanager,ExitStack
import time,torch
import early,wideauto,pagepool
class Slots(wideauto.Slots):
    def allocate(self,size):
        counts=2+min(len(self.selected),max(0,(pagepool.available()-(32<<30))//size-2))
        self.held=self.selected[:counts-2]
        self.stats.update(page_mode=self.policy,total_slots=counts,retire_s={})
        self.stacks=[]
        self.done=[]
        hosts,devs=[],[]
        start=time.perf_counter()
        for j in range(counts):
            ctx=self.ctx.enter_context(ExitStack())
            self.stacks.append(ctx)
            hh,dd=ctx.enter_context(pagepool.storage(size,self.policy,1,self.stats))
            hosts.append(hh[0])
            devs.append(dd[0])
        self.stats['allocation_s']=time.perf_counter()-start
        return hosts,devs
    def retire(self,j):
        torch.cuda.set_device(0)
        t0=time.perf_counter()
        self.stacks[j].close()
        self.stats['retire_s'][j]=time.perf_counter()-t0
    def release(self,j,hosts,devs):
        assert j>=2 and hosts[j] is not None
        hosts[j]=devs[j]=None
        self.done.append(self.worker.submit(self.retire,j))
    @contextmanager
    def io_stage(self,files,workers,stats):
        try:
            hh,dd=self.job.result()
            with early.runstage(files,self.workers,hh,dd,stats=stats,held=self.held,chunk=self.chunk,blocks=self.blocks,retire=self):yield
        finally:
            self.close()
            self.job=None
            for job in self.done:job.result()
