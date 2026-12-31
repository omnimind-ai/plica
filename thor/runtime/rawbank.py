"""Direct read from unmodified safetensors offsets. Keep tensor starts, align only I/O."""
from hostbank import Slots as Base, Cache, early, patch
from bankfiles import direct
def layout(path,pair,host,chunk,pool,barrier,blocks):
    dev,expert_dev,kind=pair
    assert kind=='direct' and barrier and blocks and host.data_ptr()%4096==0
    obj=Cache(path,dev)
    obj.expert_dev=expert_dev
    view=memoryview(host.numpy())
    cursor=[0,0]
    jobs=[[],[]]
    for key in obj.offsets:
        a,b=obj.meta[key]['data_offsets']
        file_start=obj.base+a
        bank=int(early.expert(key))
        skip=file_start%4096 if bank else 0
        fetch=((b-a+skip+4095)//4096)*4096 if bank else b-a
        x=cursor[bank]
        cursor[bank]=x+(fetch+255)//256*256
        obj.offsets[key]=(x+skip,x+skip+b-a)
        y=x+bank*len(dev)
        assert y+fetch<=len(view) and (bank or cursor[0]<=len(dev))
        assert file_start-skip+fetch<=path.stat().st_size
        if bank:
            assert (x|fetch|y|(file_start-skip))%4096==0
            if key.endswith('.weight'):assert skip>=4 and skip+b-a+4<=fetch
        for j in range(0,fetch,chunk):
            jobs[bank].append((direct if bank else early.readall,y+j,file_start-skip+j,min(fetch-j,chunk)))
    core,obj.bank=([pool.submit(fn,path,view,*args) for fn,*args in group] for group in jobs)
    for task in core:task.result()
    return obj
class Slots(Base):
    kind='direct'
    workers=6
    chunk=8
    def configure(self,stack,a):
        super().configure(stack,a)
        stack.enter_context(patch.object(early,'layout',layout))
        return a
