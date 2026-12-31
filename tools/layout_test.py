"""Check rank slices from actual verified shard headers, with no torch or tensor reads."""
import json,sys,ast,pathlib
from pathlib import Path

def check(root):
    tree=ast.parse(Path(__file__).with_name('dual_load.py').read_text())
    tree.body=[fn for fn in tree.body if isinstance(fn,ast.FunctionDef) and fn.name in ('local_meta','plan')]
    ns={}
    exec(compile(tree,'dual_load.py','exec'),ns)
    rows=[]
    for i in range(40):
        path=root/f'model-{i+2:05}-of-00041.safetensors'
        with path.open('rb') as f:
            head=int.from_bytes(f.read(8),'little')
            meta=json.loads(f.read(head))
        for rank in (0,1):
            local=ns['local_meta'](meta,rank)
            spans=ns['plan'](local)
            owners={key:m for key,m in local.items() if '.moe_mlp.W_' in key and not key.endswith('quant')}
            size=sum(b-a for a,b in spans)
            rows.append(dict(i=i,rank=rank,size=size,pieces=len(spans),splits=len(owners)))
            assert len(owners)==(6 if 2<=i<=37 else 0)
            for key,m in local.items():
                a,b=m['data_offsets']
                p,q=meta[key]['data_offsets']
                if key in owners:
                    assert m['shape'][0]==2048 and (a,b)==((p,(p+q)//2) if rank==0 else ((p+q)//2,q))
                else:
                    assert (a,b)==(p,q)
                u,= [u for u,v in spans if u<=a<b<=v]
                step={'BF16':2,'F32':4}.get(m['dtype'],1)
                assert (a-u)%step==0 and (head+8+a)%step==0
            assert size==sum(m['data_offsets'][1]-m['data_offsets'][0] for m in local.values())
        assert rows[-1]['size']==rows[-2]['size']
    print(json.dumps(rows))
if __name__=='__main__': check(Path(sys.argv[1]))
