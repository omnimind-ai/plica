"""One page-aligned CPU stage. Overwrite only after the last blocking H2D."""
import os,mmap,time,threading,ctypes
from concurrent.futures import ThreadPoolExecutor
import stream
from runtime import INDEX,W,ROOT,t

_io_lib=False
_io_compact_lib=False
def _get_fast_odirect():
    global _io_lib
    if _io_lib is False:
        so=ROOT/'libfast_ops.so'
        if so.is_file():
            try:
                lib=ctypes.CDLL(str(so))
                fn=lib.fast_odirect_read_spans
                fn.argtypes=[ctypes.c_char_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,
                             ctypes.c_int,ctypes.c_uint64,ctypes.c_int]
                fn.restype=ctypes.c_int
                _io_lib=fn
            except AttributeError:
                _io_lib=None
        else:
            _io_lib=None
    return _io_lib

def _get_fast_odirect_compact():
    global _io_compact_lib
    if _io_compact_lib is False:
        so=ROOT/'libfast_ops.so'
        if so.is_file():
            try:
                lib=ctypes.CDLL(str(so))
                fn=lib.fast_odirect_read_compact
                fn.argtypes=[ctypes.c_char_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,
                             ctypes.c_int,ctypes.c_uint64,ctypes.c_int]
                fn.restype=ctypes.c_int
                _io_compact_lib=fn
            except AttributeError:
                _io_compact_lib=None
        else:
            _io_compact_lib=None
    return _io_compact_lib

def _odirect_threads():
    try:
        ncpu=len(os.sched_getaffinity(0))
    except Exception:
        ncpu=os.cpu_count() or 6
    return min(8,max(4,ncpu-2))

def shard(i):
    return W/'nvfp4'/INDEX[f'block.layers.{i}.attention.linear_proj.weight']

def page_ranges(spans,size):
    merged=[]
    for a,b in sorted(spans):
        if not 0<=a<b<=size:raise ValueError((a,b,size))
        lo=a//4096*4096
        hi=min((b+4095)//4096*4096,size)
        if merged and lo<=merged[-1][1]:
            merged[-1][1]=max(hi,merged[-1][1])
        else:merged.append([lo,hi])
    return merged

class Stage:
    def __init__(self,parallel=4,ranges=None,io_lock=None):
        self.ranges=ranges
        self.io_lock=io_lock
        size=max(shard(i).stat().st_size for i in (ranges if ranges else range(40)))
        self.buf=mmap.mmap(-1,(size+4095)//4096*4096,flags=mmap.MAP_ANONYMOUS|mmap.MAP_PRIVATE)
        self.pool=ThreadPoolExecutor(parallel)
        self.reader=ThreadPoolExecutor(1)
        self.parallel=parallel
        self.pending=None

    def fetch(self,path,spans=None,wait_fn=None):
        if wait_fn is not None:
            wait_fn()
        if self.io_lock is not None:
            self.io_lock.acquire()
        try:
            size=path.stat().st_size
            target=page_ranges(spans,size) if spans else [[0,size]]
            if size>len(self.buf):raise ValueError((size,len(self.buf)))
            amount=sum(b-a for a,b in target)
            # Only the single-device pipeline owns a serialized reader.
            # Keep independent distributed slots on their original preadv path.
            fast_fn=_get_fast_odirect() if self.io_lock is not None else None
            if fast_fn is not None:
                n_sp=len(target)
                Arr=ctypes.c_uint64*n_sp
                st_arr=Arr(*(a for a,_ in target))
                en_arr=Arr(*(b for _,b in target))
                buf_addr=ctypes.addressof(ctypes.c_char.from_buffer(self.buf))
                nt=_odirect_threads()
                start=time.perf_counter()
                rc=fast_fn(str(path).encode(),ctypes.c_void_p(buf_addr),st_arr,en_arr,n_sp,2<<20,nt)
                if rc!=0:raise IOError((path,rc))
                return time.perf_counter()-start,amount
            block=8<<20
            pieces=[(p,min(p+block,b)) for a,b in target for p in range(a,b,block)]
            fd=os.open(path,os.O_RDONLY|os.O_DIRECT)
            start=time.perf_counter()
            def piece(worker):
                total=0
                for p,end in pieces[worker::self.parallel]:
                    n=os.preadv(fd,[memoryview(self.buf)[p:(end+4095)//4096*4096]],p)
                    if n!=end-p:raise IOError((path,p,n,end))
                    total+=n
                return total
            try:
                got=sum(self.pool.map(piece,range(self.parallel)))
            finally:
                os.close(fd)
            assert got==amount
            return time.perf_counter()-start,got
        finally:
            if self.io_lock is not None:
                self.io_lock.release()

    def submit(self,i,wait_fn=None):
        assert self.pending is None
        self.pending=(i,self.reader.submit(self.fetch,shard(i),self.ranges[i] if self.ranges else None,wait_fn))

    def wait_idle(self):
        if self.pending is not None:
            self.pending[1].result()
            self.pending=None

    def consume(self,i):
        start=time.perf_counter()
        if self.pending is None:self.submit(i)
        actual,future=self.pending
        if actual!=i:raise ValueError((actual,i))
        sec,n=future.result()
        self.pending=None
        return dict(disk_s=sec,exposed_s=time.perf_counter()-start,file_bytes=n)

    def close(self):
        self.reader.shutdown()
        self.pool.shutdown()
        self.buf.close()

def _clean_meta(meta):
    return {k:v for k,v in meta.items() if k!='__metadata__'}

def _plan_full(meta):
    starts={m['data_offsets'][0] for k,m in meta.items()
            if '.moe_mlp.W_' in k and k.endswith(('.weight','.weight_scale'))}
    spans=[]
    for a,b in sorted(m['data_offsets'] for m in meta.values()):
        assert 0<=a<b
        if spans and spans[-1][1]==a and a not in starts:
            spans[-1][1]=b
        else:
            spans.append([a,b])
    return spans

class _SingleDevicePacked(stream.Packed):
    def __init__(self,meta,buffers,nosync=False):
        self.meta=meta
        self.buffers=buffers
        self.total=0
        self.io=self.device_time=0.
        self.host_small={}
        if nosync:
            for k in meta:
                if k.endswith('.comfy_quant'):
                    self.host_small[k]=self._load_raw(k).cpu()
    def _load_raw(self,key,i=0,j=None):
        m=self.meta[key]
        dtype={'BF16':t.bfloat16,'F32':t.float32,'I8':t.int8,'U8':t.uint8,'F8_E4M3':t.float8_e4m3fn}[m['dtype']]
        a,b=m['data_offsets']
        for start,stop,buf in self.buffers:
            if start<=a<b<=stop:
                return buf[a-start:b-start].view(dtype).view(m['shape'] or [1])[i:j]
        raise ValueError(key)
    def tensor(self,key,i=0,j=None,dev=True):
        if not dev and i==0 and j is None and key in self.host_small:
            v=self.host_small[key]
            self.total+=v.numel()*v.element_size()
            return v
        v=self._load_raw(key,i,j)
        self.total+=v.numel()*v.element_size()
        return v if dev else v.cpu()

class _FastStagedPacked(stream.Packed):
    def __init__(self,data,meta,end,staged):
        self.data=data
        self.meta=meta
        self.end=end
        self.staged=staged
        self.total=0
        self.io=self.device_time=0.

class _FastMappedPacked(_FastStagedPacked):
    partial = None
    def __init__(self,data,meta,end,staged,mapping):
        super().__init__(data,meta,end,staged)
        self.gpu=mapping.gpu
        self.address=mapping.host
    def tensor(self,key,i=0,j=None,dev=True):
        if self.partial is not None and self.partial.key == key:
            if not dev or i != 0 or j != self.meta[key]['shape'][0]:
                raise ValueError((key, i, j, dev))
            if self.partial.codes is None:
                # First pass reads the complete shard. Copy on the same stream as MoE.
                self.partial.codes = self._mapped_tensor(key,i,j,dev).clone()
            else:
                self.total += self.partial.codes.nbytes
            return self.partial.codes
        return self._mapped_tensor(key,i,j,dev)

    def _mapped_tensor(self,key,i,j,dev):
        v=super().tensor(key,i,j,dev=False)
        if not dev:return v
        offset=v.data_ptr()-self.address
        size=v.element_size()*v.numel()
        assert 0<=offset<=self.gpu.numel()-size
        view=self.gpu.narrow(0,offset,size).view(v.dtype).view(v.shape)
        if key.endswith(('.weight_scale','.weight_scale_2')) or (
                key.endswith('.weight') and key[:-7]+'.comfy_quant' in self.meta):
            return view
        return view.clone()

def _materialize_single(src,layer,i):
    weights={name:src.build(f'block.layers.{i}.'+name,ref,4)
             for name,ref in layer.state_dict().items()}
    layer.load_state_dict(weights,assign=True,strict=True)
    return dict(io=src.io,h2d_and_wait=src.device_time,bytes=src.total)

class _SingleEagerStage:
    """CUDA-event-gated 2/3-slot O_DIRECT pipeline with serialized sequential NVMe reads."""
    def __init__(self,plan_seq,steady_seq,mapped=False,nslots=2):
        self.io_lock=threading.Lock()
        self.slots=[Stage(io_lock=self.io_lock) for _ in range(nslots)]
        self.views=[None]*nslots
        self.mapped=mapped
        self.plan=list(plan_seq)
        self.steady=list(steady_seq)
        self.lock=threading.Lock()
        self.started=False
        self.consume_idx=0

    def kickoff(self):
        with self.lock:
            if self.started:return
            self.started=True
            n=min(len(self.slots),len(self.plan))
            for t_idx in range(n):
                self.slots[t_idx].submit(self.plan[t_idx],None)

    def reset_plan(self,seq):
        for slot in self.slots:slot.wait_idle()
        with self.lock:
            self.plan=list(seq)
            self.consume_idx=0
            self.started=False

    def consume(self,i):
        self.kickoff()
        nslots=len(self.slots)
        with self.lock:
            ticket=self.consume_idx
            self.consume_idx+=1
            s=ticket%nslots
            while ticket>=len(self.plan):
                self.plan.extend(self.steady if self.steady else [i])
            if self.slots[s].pending is None:
                self.slots[s].submit(self.plan[ticket],None)
        slot=self.slots[s]
        stats=slot.consume(i)
        view=None
        if self.mapped:
            if self.views[s] is None:
                from uma import Mapping
                self.views[s]=Mapping(slot.buf)
            view=self.views[s]
            stats['mapped_bytes']=view.size
        stats['_ticket']=ticket
        stats['_buf']=slot.buf
        stats['_view']=view
        return stats

    def release_slot(self,ticket,wait_fn=None):
        nslots=len(self.slots)
        nxt_ticket=ticket+nslots
        s=ticket%nslots
        with self.lock:
            if nxt_ticket>=len(self.plan):
                return
            nxt_layer=self.plan[nxt_ticket]
        self.slots[s].submit(nxt_layer,wait_fn)

    def close(self):
        for slot in self.slots:slot.wait_idle()
        for view in self.views:
            if view is not None:view.close()
        self.views=[None]*len(self.slots)
        for slot in self.slots:slot.close()

def _select_single_keep(flags,stop):
    if stop<40:return set()
    if 'keep15s' in flags:
        return {0,1,38,39,4,7,10,13,17,20,23,26,30,33,36}
    if 'keep14s' in flags:
        return {0,1,38,39,4,7,11,14,18,21,25,28,32,35}
    if 'keep13s' in flags:
        return {0,1,38,39,4,8,12,16,20,24,28,32,35}
    if 'keep12s' in flags:
        return {0,1,38,39,4,8,13,17,22,26,31,35}
    if 'keep10s' in flags:
        return {0,1,38,39,5,11,17,23,29,35}
    if 'keep8s' in flags:
        return {0,1,38,39,8,16,24,32}
    if 'keep4s' in flags:
        return {0,1,38,39}
    if 'keep22d' in flags:
        if 'w4a8_moe' in flags or 'fp8_moe' in flags:
            return {0,1,38,39,4,7,11,14,18,21,25,28,32,35}
        return {0,1,38,39,5,11,17,23,29,35}
    if 'keep9' in flags:
        return {0,1,38,39,8,16,24,32}
    return set()

class _CompactChunkSlot:
    """1.69 GiB page-aligned O_DIRECT slot for one 1024-expert MoE chunk (vs 6.96 GiB full-layer Stage)."""
    BUF_BYTES = 1732 << 20

    def __init__(self, io_lock):
        self.io_lock = io_lock
        self.buf = mmap.mmap(-1, self.BUF_BYTES, flags=mmap.MAP_ANONYMOUS | mmap.MAP_PRIVATE)
        self.buf_addr = ctypes.addressof(ctypes.c_char.from_buffer(self.buf))
        self.reader = ThreadPoolExecutor(1)
        self.pending = None

    def fetch_chunk(self, spec, wait_fn=None):
        if wait_fn is not None:
            wait_fn()
        fn = _get_fast_odirect_compact()
        assert fn is not None, "libfast_ops.so with fast_odirect_read_compact required"
        path_b, st_arr, en_arr, dst_arr, n_sp, total_bytes = spec['io_args']
        nt = _odirect_threads()
        with self.io_lock:
            start = time.perf_counter()
            rc = fn(path_b, ctypes.c_void_p(self.buf_addr), st_arr, en_arr, dst_arr, n_sp, 2 << 20, nt)
            if rc != 0:
                raise IOError((path_b, rc))
            return time.perf_counter() - start, total_bytes

    def submit(self, key, spec, wait_fn=None):
        assert self.pending is None
        self.pending = (key, self.reader.submit(self.fetch_chunk, spec, wait_fn))

    def wait_idle(self):
        if self.pending is not None:
            self.pending[1].result()
            self.pending = None

    def consume(self, expected_key, spec):
        start = time.perf_counter()
        if self.pending is None:
            self.submit(expected_key, spec, None)
        actual, fut = self.pending
        if actual != expected_key:
            raise ValueError((actual, expected_key))
        sec, nbytes = fut.result()
        self.pending = None
        return sec, time.perf_counter() - start, nbytes

    def close(self):
        self.wait_idle()
        self.reader.shutdown()
        self.buf.close()


class _ChunkedMoELoader:
    """Sub-layer 1024-expert chunked streaming + all-40-layer non-MoE resident + 48+ chunk resident cache."""
    MOE_BIG_SUFFIXES = (
        '.mlp.moe_mlp.W_down.weight_scale',
        '.mlp.moe_mlp.W_gate_up.weight_scale',
        '.mlp.moe_mlp.W_down.weight',
        '.mlp.moe_mlp.W_gate_up.weight',
    )

    def __init__(self, stop, flags):
        self.stop = stop
        self.flags = set(flags)
        self.wrap = 'wrap' in self.flags
        self.nosync = 'nosync' in self.flags
        if 'keep52c' in self.flags:
            n_keep = 52
        elif 'keep50c' in self.flags:
            n_keep = 50
        elif 'keep46c' in self.flags:
            n_keep = 46
        elif 'keep44c' in self.flags:
            n_keep = 44
        else:
            n_keep = int(os.getenv('CHUNK_KEEP', '42'))
        self.n_keep = max(0, min(144, n_keep))
        # Cache whole evenly-spaced MoE layers first (4 chunks/layer) + remainder chunks on one layer
        # to eliminate intra-file seeks on cached layers while keeping 1.69 GiB chunk granularity!
        n_full_moe = self.n_keep // 4
        rem_chunks = self.n_keep % 4
        full_layers = [
            2 + k for k in range(36)
            if ((k + 1) * n_full_moe) // 36 > (k * n_full_moe) // 36
        ]
        self.keep_chunks = {(lyr, c) for lyr in full_layers for c in range(4)}
        if rem_chunks > 0:
            rem_candidates = [2 + k for k in range(36) if (2 + k) not in full_layers]
            if rem_candidates:
                mid_lyr = rem_candidates[len(rem_candidates) // 2]
                for c in range(rem_chunks):
                    self.keep_chunks.add((mid_lyr, c))
        self.non_moe_cache = {}
        self.chunk_cache = {}
        self.moe_g_scales = {}
        self.chunk_specs = {}
        self.headers = None
        self.slots = None
        self.views = None
        self.io_lock = threading.Lock()
        self.lock = threading.Lock()
        self.plan = []
        self.steady = []
        self.consume_idx = 0
        self.started = False
        self.step_num = 0
        self.scale_ws = None
        self._prewarm_pool = None
        self._prewarm_fut = None
        self._prewarm_data = None
        self._acc_disk_s = 0.0
        self._acc_exp_s = 0.0
        self._acc_bytes = 0

    def _build_metadata(self):
        if self.headers is not None:
            return
        self.headers = []
        for i in range(self.stop):
            p = shard(i)
            src = stream.Packed(p)
            try:
                data, meta, end = src.data, _clean_meta(src.meta), src.end
            finally:
                src.f.close()
            big_keys = {f'block.layers.{i}' + sfx for sfx in self.MOE_BIG_SUFFIXES}
            has_moe = all(k in meta for k in big_keys)
            nm_meta = {k: v for k, v in meta.items() if k not in big_keys}
            self.headers.append((p, data, meta, nm_meta, end, has_moe))
            if has_moe:
                path_b = str(p).encode()
                for c in range(4):
                    starts, ends, dsts = [], [], []
                    slices = {}
                    dst_cursor = 0
                    for sfx in self.MOE_BIG_SUFFIXES:
                        full_k = f'block.layers.{i}' + sfx
                        a0, b0 = meta[full_k]['data_offsets']
                        q_len = (b0 - a0) // 4
                        raw_a = data + a0 + c * q_len
                        raw_b = raw_a + q_len
                        lo = (raw_a // 4096) * 4096
                        hi = min(((raw_b + 4095) // 4096) * 4096, end)
                        starts.append(lo)
                        ends.append(hi)
                        dsts.append(dst_cursor)
                        slices[sfx] = (dst_cursor + (raw_a - lo), q_len)
                        dst_cursor += ((hi - lo + 4095) // 4096) * 4096
                    assert dst_cursor <= _CompactChunkSlot.BUF_BYTES
                    n_sp = len(starts)
                    Arr = ctypes.c_uint64 * n_sp
                    io_args = (path_b, Arr(*starts), Arr(*ends), Arr(*dsts), n_sp, sum(e - s for s, e in zip(starts, ends)))
                    self.chunk_specs[(i, c)] = dict(io_args=io_args, slices=slices)

        step1_chunks = [(i, c) for i in range(2, 38) if i < self.stop for c in range(4)]
        self.steady = [ck for ck in step1_chunks if ck not in self.keep_chunks]
        if self.wrap and self.steady:
            n_steps = int(os.getenv('STEPS', '16'))
            self.plan = step1_chunks + self.steady * max(0, n_steps - 1)
        else:
            self.plan = list(step1_chunks)

    def _read_all_non_moe_cpu(self):
        self._build_metadata()
        fn = _get_fast_odirect_compact()
        assert fn is not None
        layer_plans = []
        total_aligned = 0
        for i, (p, data, meta, nm_meta, end, _) in enumerate(self.headers):
            raw_spans = _plan_full(nm_meta)
            starts, ends, dsts, span_map = [], [], [], []
            for a, b in raw_spans:
                ra, rb = data + a, data + b
                lo = (ra // 4096) * 4096
                hi = min(((rb + 4095) // 4096) * 4096, end)
                starts.append(lo)
                ends.append(hi)
                dsts.append(total_aligned)
                span_map.append((a, b, total_aligned + (ra - lo)))
                total_aligned += ((hi - lo + 4095) // 4096) * 4096
            layer_plans.append((i, p, starts, ends, dsts, span_map))

        nm_buf = mmap.mmap(-1, total_aligned, flags=mmap.MAP_ANONYMOUS | mmap.MAP_PRIVATE)
        nm_addr = ctypes.addressof(ctypes.c_char.from_buffer(nm_buf))
        nt = _odirect_threads()
        t0 = time.perf_counter()
        bytes_read = 0
        for i, p, starts, ends, dsts, _ in layer_plans:
            n_sp = len(starts)
            Arr = ctypes.c_uint64 * n_sp
            with self.io_lock:
                rc = fn(str(p).encode(), ctypes.c_void_p(nm_addr), Arr(*starts), Arr(*ends), Arr(*dsts), n_sp, 2 << 20, nt)
            if rc != 0:
                nm_buf.close()
                raise IOError((p, rc))
            bytes_read += sum(e - s for s, e in zip(starts, ends))
        nm_sec = time.perf_counter() - t0

        # Allocate 4 compact 1.69 GiB slots (6.76 GiB total vs 13.91 GiB for 2 full-layer slots!)
        nslots = 3 if 'stage3' in self.flags else 4
        self.slots = [_CompactChunkSlot(self.io_lock) for _ in range(nslots)]
        self.views = [None] * nslots
        self._kickoff_slots()
        return nm_buf, layer_plans, nm_sec, bytes_read

    def prewarm_during_te(self):
        if self._prewarm_fut is not None or self.non_moe_cache or _get_fast_odirect_compact() is None:
            return
        self._prewarm_pool = ThreadPoolExecutor(1, thread_name_prefix='te_prewarm')
        self._prewarm_fut = self._prewarm_pool.submit(self._read_all_non_moe_cpu)

    def _kickoff_slots(self):
        with self.lock:
            if self.started:
                return
            self.started = True
            n = min(len(self.slots), len(self.plan))
            for t_idx in range(n):
                ck = self.plan[t_idx]
                self.slots[t_idx].submit(ck, self.chunk_specs[ck], None)

    def _finalize_init_on_main(self):
        import tc_ext
        # Pre-allocate unified 3.03 GB shared scratch arena at bottom of GPU memory first!
        tc_ext.get_shared_scratch(t.device('cuda'), 30768 * 8 * 4 * 3072)

        w0 = time.perf_counter()
        if self._prewarm_fut is not None:
            nm_buf, layer_plans, nm_sec, nm_bytes = self._prewarm_fut.result()
            self._prewarm_fut = None
            self._prewarm_pool.shutdown(wait=False)
            self._prewarm_pool = None
        else:
            nm_buf, layer_plans, nm_sec, nm_bytes = self._read_all_non_moe_cpu()
        wait_s = time.perf_counter() - w0

        try:
            for i, _, _, _, _, span_map in layer_plans:
                _, _, _, nm_meta, _, has_moe = self.headers[i]
                bufs = [
                    (a, b, t.frombuffer(nm_buf, offset=boff, count=b - a, dtype=t.uint8).cuda())
                    for a, b, boff in span_map
                ]
                dp = _SingleDevicePacked(nm_meta, bufs, nosync=True)
                self.non_moe_cache[i] = dp
                if has_moe:
                    gu_g = dp.tensor(f'block.layers.{i}.mlp.moe_mlp.W_gate_up.weight_scale_2').view(-1)
                    dn_g = dp.tensor(f'block.layers.{i}.mlp.moe_mlp.W_down.weight_scale_2').view(-1)
                    self.moe_g_scales[i] = (gu_g, dn_g)
        finally:
            nm_buf.close()

        self.scale_ws = (
            t.empty((1024, 4096, 32), dtype=t.float8_e4m3fn, device='cuda'),
            t.empty((1024, 512, 128), dtype=t.float8_e4m3fn, device='cuda'),
        )
        t.cuda.empty_cache()
        self._acc_disk_s += nm_sec
        self._acc_exp_s += wait_s
        self._acc_bytes += nm_bytes

    def _release_chunk_slot(self, ticket, wait_fn=None):
        nslots = len(self.slots)
        nxt_ticket = ticket + nslots
        s = ticket % nslots
        with self.lock:
            if nxt_ticket >= len(self.plan):
                return
            nxt_ck = self.plan[nxt_ticket]
        self.slots[s].submit(nxt_ck, self.chunk_specs[nxt_ck], wait_fn)

    def get_moe_chunk(self, i, c):
        ck = (i, c)
        if ck in self.chunk_cache:
            gu_w, gu_s, gu_g, dn_w, dn_s, dn_g = self.chunk_cache[ck]
            return gu_w, gu_s, gu_g, dn_w, dn_s, dn_g, None

        self._kickoff_slots()
        nslots = len(self.slots)
        spec = self.chunk_specs[ck]
        with self.lock:
            ticket = self.consume_idx
            self.consume_idx += 1
            s = ticket % nslots
            while ticket >= len(self.plan):
                self.plan.extend(self.steady if self.steady else [ck])
            if self.slots[s].pending is None:
                self.slots[s].submit(self.plan[ticket], self.chunk_specs[self.plan[ticket]], None)
        slot = self.slots[s]
        d_sec, e_sec, nbytes = slot.consume(ck, spec)
        self._acc_disk_s += d_sec
        self._acc_exp_s += e_sec
        self._acc_bytes += nbytes

        gu_g_all, dn_g_all = self.moe_g_scales[i]
        e0, e1 = c * 1024, (c + 1) * 1024
        gu_g_sub = gu_g_all[e0:e1]
        dn_g_sub = dn_g_all[e0:e1]
        sl = spec['slices']

        if ck in self.keep_chunks:
            o_dns, l_dns = sl['.mlp.moe_mlp.W_down.weight_scale']
            o_gus, l_gus = sl['.mlp.moe_mlp.W_gate_up.weight_scale']
            o_dnw, l_dnw = sl['.mlp.moe_mlp.W_down.weight']
            o_guw, l_guw = sl['.mlp.moe_mlp.W_gate_up.weight']
            dn_s_gpu = t.frombuffer(slot.buf, offset=o_dns, count=l_dns, dtype=t.uint8).cuda().view(t.float8_e4m3fn).view(1024, 512, 128)
            gu_s_gpu = t.frombuffer(slot.buf, offset=o_gus, count=l_gus, dtype=t.uint8).cuda().view(t.float8_e4m3fn).view(1024, 4096, 32)
            dn_w_gpu = t.frombuffer(slot.buf, offset=o_dnw, count=l_dnw, dtype=t.uint8).cuda().view(1024, 512, 1024)
            gu_w_gpu = t.frombuffer(slot.buf, offset=o_guw, count=l_guw, dtype=t.uint8).cuda().view(1024, 4096, 256)
            self._release_chunk_slot(ticket, None)
            entry = (gu_w_gpu, gu_s_gpu, gu_g_sub, dn_w_gpu, dn_s_gpu, dn_g_sub)
            self.chunk_cache[ck] = entry
            if len(self.chunk_cache) % 16 == 0 or len(self.chunk_cache) == len(self.keep_chunks):
                t.cuda.empty_cache()
            return gu_w_gpu, gu_s_gpu, gu_g_sub, dn_w_gpu, dn_s_gpu, dn_g_sub, None

        if self.views[s] is None:
            from uma import Mapping
            self.views[s] = Mapping(slot.buf)
        gview = self.views[s].gpu
        o_dns, l_dns = sl['.mlp.moe_mlp.W_down.weight_scale']
        o_gus, l_gus = sl['.mlp.moe_mlp.W_gate_up.weight_scale']
        o_dnw, l_dnw = sl['.mlp.moe_mlp.W_down.weight']
        o_guw, l_guw = sl['.mlp.moe_mlp.W_gate_up.weight']

        gu_s_ws, dn_s_ws = self.scale_ws
        gu_s_ws.copy_(gview.narrow(0, o_gus, l_gus).view(t.float8_e4m3fn).view(1024, 4096, 32), non_blocking=True)
        dn_s_ws.copy_(gview.narrow(0, o_dns, l_dns).view(t.float8_e4m3fn).view(1024, 512, 128), non_blocking=True)
        gu_w_view = gview.narrow(0, o_guw, l_guw).view(1024, 4096, 256)
        dn_w_view = gview.narrow(0, o_dnw, l_dnw).view(1024, 512, 1024)

        holder = {'released': False}
        def rel_cb(wfn, tk=ticket, h=holder):
            if not h['released']:
                h['released'] = True
                self._release_chunk_slot(tk, wfn)
        return gu_w_view, gu_s_ws, gu_g_sub, dn_w_view, dn_s_ws, dn_g_sub, rel_cb

    def __call__(self, model, i):
        if i == 0:
            self.step_num += 1
            if not self.non_moe_cache:
                self._finalize_init_on_main()
            elif not (self.wrap and self.steady):
                for slot in self.slots:
                    slot.wait_idle()
                with self.lock:
                    self.plan = list(self.steady)
                    self.consume_idx = 0
                    self.started = False
                self._kickoff_slots()

        layer = model.block.layers[i]
        dp = self.non_moe_cache[i]
        dp.total = 0
        _, _, _, _, _, has_moe = self.headers[i]
        import tc_ext
        weights = {}
        dummy = None
        if has_moe:
            dummy = tc_ext.register_chunked_moe(lambda half, idx=i: self.get_moe_chunk(idx, half))
        for name, ref in layer.state_dict().items():
            if has_moe and name in ('mlp.moe_mlp.W_gate_up', 'mlp.moe_mlp.W_down'):
                weights[name] = dummy.expand(ref.shape)
            else:
                weights[name] = dp.build(f'block.layers.{i}.' + name, ref, 4)
        layer.load_state_dict(weights, assign=True, strict=True)

        d_s, e_s, n_b = self._acc_disk_s, self._acc_exp_s, self._acc_bytes
        self._acc_disk_s = 0.0
        self._acc_exp_s = 0.0
        self._acc_bytes = 0
        all_res = (not has_moe) or all((i, c) in self.chunk_cache for c in range(4))
        return layer, dict(io=0.0, h2d_and_wait=0.0, bytes=dp.total + n_b,
                           disk_s=d_s, exposed_s=e_s, file_bytes=n_b, resident=all_res)

    def release_stages(self):
        if self._prewarm_fut is not None:
            try:
                nm_buf, *_ = self._prewarm_fut.result()
                nm_buf.close()
            except Exception:
                pass
            self._prewarm_fut = None
        if self._prewarm_pool is not None:
            self._prewarm_pool.shutdown(wait=True)
            self._prewarm_pool = None
        if self.slots is not None:
            for slot in self.slots:
                slot.wait_idle()
            if self.views is not None:
                for v in self.views:
                    if v is not None:
                        v.close()
                self.views = None
            for slot in self.slots:
                slot.close()
            self.slots = None
        self.scale_ws = None

    def close(self):
        self.release_stages()
        self.non_moe_cache.clear()
        self.chunk_cache.clear()
        self.moe_g_scales.clear()


class _ResidentDown:
    """Keep one intact NVFP4 tensor. Other tensors stay at their original offsets."""
    def __init__(self, index, header):
        data,meta,end = header
        self.key = f'block.layers.{index}.mlp.moe_mlp.W_down.weight'
        a,b = meta[self.key]['data_offsets']
        self.spans = [(0, data+a), (data+b, end)]
        self.codes = None


class StagedLoader:
    def __init__(self,prefetch=True,stop=40,flags=()):
        self.stage=None
        self.prefetch=prefetch
        self.stop=stop
        self.flags=set(flags)
        self.double='double' in self.flags
        self.mapped='mapped' in self.flags
        self.wrap='wrap' in self.flags
        self.nosync='nosync' in self.flags
        if 'partial_down' in self.flags and (
                not {'double','mapped','w4a8_moe'} <= self.flags or 'chunked' in self.flags or stop != 40):
            raise ValueError('partial_down requires full single-stream mapped W4A8')
        self._chunked=None
        if (self.double and self.mapped and 'w4a8_moe' in self.flags
                and 'chunked' in self.flags and stop==40):
            self._chunked=_ChunkedMoELoader(stop,self.flags)
        self.partial = {}
        self.keep_set=_select_single_keep(self.flags,stop) if (self.double and self._chunked is None) else set()
        if 'paced_io' in self.flags:
            if (not {'partial_down','double','mapped','w4a8_moe','keep22d'} <= self.flags
                    or self._chunked is not None or self.stop != 40 or 'stage3' in self.flags):
                raise ValueError("paced_io requires the 40-layer double-buffered partial_down path")
            # Two-slot schedule for the measured per-shard latencies on a single GB10.
            self.keep_set = {0,1,4,8,10,13,17,20,23,27,30,33,38,39}
        self.cache={}
        self.headers=None
        self.steady=None
        self.step_num=0

    def prewarm_during_te(self):
        if self._chunked is not None:
            self._chunked.prewarm_during_te()

    def _init_async(self):
        self.headers=[]
        for idx in range(self.stop):
            src=stream.Packed(shard(idx))
            try:
                self.headers.append((src.data,_clean_meta(src.meta),src.end))
            finally:
                src.f.close()
        step1=list(range(self.stop))
        self.steady=[j for j in range(self.stop) if j not in self.keep_set]
        self._wrapped=bool(self.wrap and self.steady)
        if self._wrapped:
            n_steps=int(os.getenv('STEPS','16'))
            plan_seq=step1+self.steady*max(0,n_steps-1)
        else:
            plan_seq=step1
        nslots=3 if 'stage3' in self.flags else 2
        self.stage=_SingleEagerStage(plan_seq,self.steady,mapped=self.mapped,nslots=nslots)
        if 'partial_down' in self.flags:
            indices = (10, 17)
            if 'paced_io' in self.flags:
                indices = (16, 37)
                if 'reuse_ws' in self.flags:
                    indices = (7, 16, 26, 37)
            for idx in indices:
                if idx not in self.keep_set:
                    self.partial[idx] = _ResidentDown(idx, self.headers[idx])
            # Stage.submit snapshots the ranges before issuing the read. Enable
            # skipping only once the first pass has actually consumed the codes.
            for slot in self.stage.slots:
                slot.ranges = dict.fromkeys(range(self.stop))
        self.stage.kickoff()

    def __call__(self,model,i):
        if self._chunked is not None:
            return self._chunked(model,i)
        if not self.double:
            if self.stage is None:self.stage=Stage()
            info=self.stage.consume(i)
            layer,data=stream.load_layer(model,i,staged=self.stage.buf)
            if self.prefetch and i+1<self.stop:
                self.stage.submit(i+1)
            return layer,dict(**data,**info)

        if i==0:
            self.step_num+=1
            if self.stage is None:
                self._init_async()
            elif self.step_num==2:
                t.cuda.empty_cache()
                if not self._wrapped:
                    self.stage.reset_plan(self.steady)
                    self.stage.kickoff()
            elif not self._wrapped:
                self.stage.reset_plan(self.steady)
                self.stage.kickoff()

        layer=model.block.layers[i]
        if i in self.cache:
            dp=self.cache[i]
            dp.total=0
            stats=_materialize_single(dp,layer,i)
            return layer,dict(**stats,disk_s=0.,exposed_s=0.,file_bytes=0,resident=True)

        info=self.stage.consume(i)
        ticket=info.pop('_ticket')
        cpu=info.pop('_buf')
        mapping=info.pop('_view')
        data,meta,end=self.headers[i]

        if i in self.keep_set:
            bufs=[(a,b,t.frombuffer(cpu,offset=data+a,count=b-a,dtype=t.uint8).cuda())
                  for a,b in _plan_full(meta)]
            self.stage.release_slot(ticket,None)
            self.cache[i]=_SingleDevicePacked(meta,bufs,nosync=self.nosync)
            if len(self.cache)%4==0 or len(self.cache)==len(self.keep_set):
                t.cuda.empty_cache()
            stats=_materialize_single(self.cache[i],layer,i)
            info['fill']=sum(b-a for a,b,_ in bufs)
            return layer,dict(**stats,**info)

        if mapping is not None:
            src=_FastMappedPacked(data,meta,end,cpu,mapping)
            src._mapping=mapping
            src.partial = self.partial.get(i)
            holder={'released':False}
            def rel_cb(wfn,tk=ticket,h=holder):
                if not h['released']:
                    h['released']=True
                    self.stage.release_slot(tk,wfn)
            src._slot_cb=rel_cb
            try:
                stats=_materialize_single(src,layer,i)
                if src.partial is not None and src.partial.codes is not None:
                    for slot in self.stage.slots:
                        slot.ranges[i] = src.partial.spans
            finally:
                if not holder['released'] and not getattr(src,'_claimed_cb',False):
                    ev=t.cuda.Event()
                    ev.record()
                    src._slot_cb(ev.synchronize)
        else:
            src=_FastStagedPacked(data,meta,end,cpu)
            try:
                stats=_materialize_single(src,layer,i)
            finally:
                self.stage.release_slot(ticket,None)
        return layer,dict(**stats,**info)

    def release_stages(self):
        if self._chunked is not None:
            self._chunked.release_stages()
            self._chunked.non_moe_cache.clear()
            self._chunked.chunk_cache.clear()
            self._chunked.moe_g_scales.clear()
        if 'paced_io' in self.flags:
            self.partial.clear()
        if self.stage:
            self.stage.close()
            self.stage=None

    def close(self):
        if self._chunked is not None:
            self._chunked.close()
        self.release_stages()
        self.cache.clear()
        self.partial.clear()
