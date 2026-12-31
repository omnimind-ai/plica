"""Cross-check matching jobs and quantify per-rank costs without adding parallel spans."""
import sys,json,statistics
from pathlib import Path

def records(root, stem):
    with (root / (stem + '.jsonl')).open() as f:
        return [json.loads(line) for line in f]

def normalize_local_hits(ledger):
    # Earlier keep22d logs tagged cache hits as reads of the logical tensor size.
    filled=set()
    for x in ledger:
        if x.get('local_fill'):
            assert x['step']==1 and x.get('local_read') and not x.get('local_resident')
            filled.add(x['index'])
        if x.get('local_resident'):
            assert x['step']>1 and x['index'] in filled and not x.get('resident')
            assert not x['network_bytes'] and not x['disk_s']
            assert x['file_bytes']==(x['bytes'] if x.get('local_read') else 0)
            x.update(local_read=False,file_bytes=0)

def check_transfer(x,features):
    if x['network_bytes']==x['bytes']:
        return
    # Early W4A8 builds skipped two 40-byte .comfy_quant records on unpack.
    # They still sent the full 2048-expert shard including both records.
    assert 'w4a8_moe' in features and 2<=x['index']<=37 and x['step']==1
    assert x['network_bytes']==x.get('fill')==3843950280
    assert x['network_bytes']-x['bytes']==2*40

def inspect(root):
    ranks=[]
    ledgers=[]
    dirs=(root,root/'peer')
    for directory in dirs:
        phases=records(directory,'results')
        ledger=records(directory,'stream')
        normalize_local_hits(ledger)
        ledgers.append(ledger)
        steps=[r['seconds'] for r in phases if r['phase']=='step']
        req=next(r for r in phases if r['phase']=='request')
        join=next(r for r in phases if r['phase']=='joined')
        cols=['disk_s','exposed_s','io','h2d_and_wait','network_bytes','file_bytes',
              'load_including_wait','distribute_wall','bytes','fill','resident','receive_s','local_read','local_resident']
        ranks.append(dict(rank=join['rank'],complete=phases[-1]['phase']=='end',
                          request={k:req[k] for k in ('prompt','seed','fps','seconds','resolution','features')},
                          steps=steps,entries=[(x['step'],x['index']) for x in ledger],
                          metrics={k:sum(x.get(k,0) for x in ledger) for k in cols},
                          max_alloc=max(x['peak'] for x in phases),
                          max_reserved=max(x['peak_reserved'] for x in phases),
                          free_min_kib=min(x['MemAvailable'] for x in phases),
                          swap_delta=max(x.get('memory.swap.current',0) for x in phases)-phases[0].get('memory.swap.current',0)))
    a,b=ranks
    assert a['request']==b['request'] and a['rank']==0 and b['rank']==1
    for rank in ranks:
        print(rank['rank'],[round(x,3) for x in rank['steps'][:3]],
              {k:round(v,3) for k,v in rank['metrics'].items()})
        if 'keep9' in rank['request']['features']:
            assert rank['metrics']['resident']==9*(len(rank['steps'])-1)
            assert rank['metrics']['fill']==9*3843950280
        if 'local33' in rank['request']['features']:
            local={0,*range(1,32,2)}
            if 'replica25' in rank['request']['features']:
                local={0,*range(1,40,2),4,8,12,16}
            if 'replica31' in rank['request']['features']:
                local={0,*range(1,40,2),*range(4,37,4),38}
                assert rank['metrics']['local_read']+rank['metrics']['local_resident']==31*len(rank['steps'])
                assert rank['metrics']['network_bytes']==rank['metrics']['fill']
            ledger=ledgers[rank['rank']]
            for x in ledger:
                assert bool(x.get('local_read') or x.get('local_resident'))==(x['index'] in local)
                if x.get('local_read'):
                    assert not x['network_bytes'] and x['bytes']<=x['file_bytes']<=x['bytes']+14*4096
                elif not (x.get('resident') or x.get('local_resident')):
                    check_transfer(x,rank['request']['features'])
        assert rank['complete'] and len(rank['steps'])==16
        assert rank['entries']==[(s,i) for s in range(1,1+len(rank['steps'])) for i in range(40)]
    assert a['metrics']['network_bytes']==b['metrics']['network_bytes']
    for left,right in zip(*ledgers):
        assert left['network_bytes']==right['network_bytes']
        assert bool(left.get('resident'))==bool(right.get('resident'))
        assert bool(left.get('local_read'))==bool(right.get('local_read'))
        assert bool(left.get('local_resident'))==bool(right.get('local_resident'))
    (root/'dual.json').write_text(json.dumps(ranks,ensure_ascii=False))
if __name__=='__main__':
    inspect(*(Path(x) for x in sys.argv[1:]))
