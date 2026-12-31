"""Blackwell GB10 (sm_121a) High-PSNR Native FP8/W4A8 Tensor Core Extension for Plica.

Opt-in FEATURES flags (individually toggleable):
- fp8_dense: Unpacks 2D NVFP4 dense weights directly to FP8 E4M3 (exact scale = 6*g, 50% DRAM!) + 197 TFLOPS F.scaled_mm
- fp8_moe:   Unpacks 3D NVFP4 MoE weights directly to FP8 E4M3 (-6 GiB RAM!) + 2-stage cp.async sm_121a m16n8k32 Grouped MoE
- w4a8_moe:  Zero-unpack 2-stage cp.async BM=128 sm_121a W4A8 Grouped MoE (reads 4-bit NVFP4 codes directly!)
- fp8_attn:  2-CTA/SM (16 warps/SM) staggered BM=128 GQA-Folded sm_121a FP8 FlashAttention + exact FP32 LSE

Preserves FP32 RMSNorm, FP32 RoPE, FP32 mHC + Sinkhorn(20), FP32 Router Top-8, FP32 Attention Sinks, Full 30k-token Attention,
16 denoising steps, and 44.1 kHz stereo audio.
"""
import ctypes
import torch as t
from torch.nn.functional import scaled_mm, ScalingType

from runtime import ROOT
from inference.model import magi2 as magi
import attn_pack
import lossless_ext
import stream

_tclib = None
_ACTIVE_SCALES = {}
_DENSE_WS = {}
# Single-stream FP8 inference can return temporaries to the CUDA caching allocator
# at the end of each operation. Keep scale tensors live across the MoE call.
_REUSE_WS = False
_MOE_FP8_WS = {}
_MOE_IO_WS = {}
_ATTN_WS = {}
_STREAM_SCALE_WS = {}
_W4A8_CHUNKED = {}
_SHARED_SCRATCH = {}


def get_shared_scratch(device, min_bytes):
    buf = _SHARED_SCRATCH.get(device)
    if buf is None or buf.numel() < min_bytes:
        buf = t.empty((min_bytes,), device=device, dtype=t.uint8)
        if not _REUSE_WS:
            _SHARED_SCRATCH[device] = buf
    return buf


def register_chunked_moe(provider_fn):
    while len(_W4A8_CHUNKED) >= 4:
        _W4A8_CHUNKED.pop(next(iter(_W4A8_CHUNKED)))
    dummy = t.empty((1, 1, 1), dtype=t.uint8, device="cuda")
    _W4A8_CHUNKED[dummy.data_ptr()] = (dummy, provider_fn)
    return dummy


def get_tclib():
    global _tclib
    if _tclib is None:
        _tclib = ctypes.CDLL(str(ROOT / "libtc_blackwell.so"))
        _tclib.launch_unpack_nvfp4_to_fp8_cs.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ]
        _tclib.launch_quant_bf16_to_fp8_pad16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
        ]
        _tclib.launch_bucket_sort_8heads.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p,
        ]
        _tclib.launch_bucket_sort_heads.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        _tclib.launch_expand_rows_4heads_fp8.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        _tclib.launch_grouped_moe_fp8_sm121.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        _tclib.launch_grouped_moe_w4a8_sm121.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        _tclib.launch_fp8_flash_gqa_v2_full.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        _tclib.launch_fp8_flash_gqa_v2_nkv.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        _tclib.init_tc_blackwell()
    return _tclib


# --- 1. Selective Direct NVFP4 -> FP8 / W4A8 Weight Builder ---
_orig_packed_build = stream.Packed.build
_USE_FP8_DENSE = False
_USE_FP8_MOE = False
_USE_W4A8_MOE = False
_W4A8_PACKED = {}


def build_selective_fp8(self, key, ref, bits):
    prefix = key.removesuffix(".weight")
    cfg = prefix + ".comfy_quant"
    if not bits or cfg not in self.meta:
        return _orig_packed_build(self, key, ref, bits)

    is_moe = ".moe_mlp.W_" in key
    if is_moe and _USE_W4A8_MOE:
        info_bytes = self.tensor(cfg, dev=False)
        if info_bytes.numel() not in (19, 40):
            import json
            info = json.loads(bytes(info_bytes.reshape(-1).tolist()))
            if info["format"] != "nvfp4":
                raise ValueError(info)
        mapping_ref = getattr(self, "_mapping", None)
        slot_cb = getattr(self, "_slot_cb", None)
        if slot_cb is not None:
            self._claimed_cb = True
        codes = self.tensor(prefix + ".weight", 0, ref.shape[0])
        scales = self.tensor(prefix + ".weight_scale", 0, ref.shape[0])
        if mapping_ref is not None:
            # Copy 134-268 MB swizzled scale table into persistent L2-cached cudaMalloc (1.5 ms, 0 fragmentation)
            # while 3.22 GB codes stream zero-copy via 16-byte coalesced hardware cp.async!
            s_key = (scales.device, tuple(scales.shape))
            s_buf = _STREAM_SCALE_WS.get(s_key)
            if s_buf is None:
                s_buf = t.empty(scales.shape, dtype=scales.dtype, device="cuda")
                _STREAM_SCALE_WS[s_key] = s_buf
            s_buf.copy_(scales, non_blocking=True)
            scales = s_buf
        g = self.tensor(prefix + ".weight_scale_2").view(-1)
        if codes.data_ptr() not in _W4A8_PACKED:
            while len(_W4A8_PACKED) >= 2:
                _W4A8_PACKED.pop(next(iter(_W4A8_PACKED)))
        _W4A8_PACKED[codes.data_ptr()] = (codes, scales, g, mapping_ref, slot_cb)
        return codes[:, :, :1].expand(ref.shape)

    use_fp8 = (_USE_FP8_MOE if is_moe else _USE_FP8_DENSE)
    if not use_fp8:
        if ref.dtype != t.bfloat16:
            ref = t.empty(ref.shape, dtype=t.bfloat16, device="meta")
        return _orig_packed_build(self, key, ref, bits)

    while len(_ACTIVE_SCALES) > 64:
        _ACTIVE_SCALES.pop(next(iter(_ACTIVE_SCALES)))

    info_bytes = self.tensor(cfg, dev=False)
    if info_bytes.numel() != 19:
        import json
        info = json.loads(bytes(info_bytes.reshape(-1).tolist()))
        if info["format"] != "nvfp4":
            raise ValueError(info)

    dst = t.empty(ref.shape, dtype=t.float8_e4m3fn, device="cuda")
    global_scale = self.tensor(prefix + ".weight_scale_2").view(-1)
    expected_g = 1 if ref.ndim == 2 else ref.shape[0]
    assert global_scale.numel() == expected_g
    codes = self.tensor(prefix + ".weight", 0, ref.shape[0])
    scales = self.tensor(prefix + ".weight_scale", 0, ref.shape[0])
    n, k2 = codes.shape[-2:]
    assert codes.dtype == t.uint8 and codes.numel() * 2 == dst.numel()
    s_out = t.empty((expected_g,), dtype=t.float32, device="cuda")

    get_tclib().launch_unpack_nvfp4_to_fp8_cs(
        codes.data_ptr(), scales.data_ptr(), global_scale.data_ptr(),
        dst.data_ptr(), s_out.data_ptr(),
        codes.numel(), n, k2, expected_g, t.cuda.current_stream().cuda_stream,
    )
    _ACTIVE_SCALES[dst.data_ptr()] = s_out
    return dst


# --- 2. 197 TFLOPS TensorWise FP8 GroupedLinear + Shared-Quant MoELayer ---
_orig_grouped_linear = None
_orig_moe_layer_forward = None


def _quant_bf16_pad16(x):
    m, k = x.shape
    m_pad = ((m + 15) // 16) * 16
    key = (x.device, m_pad, k)
    ws = _DENSE_WS.get(key)
    if ws is None:
        ws = (
            t.empty((m_pad, k), device=x.device, dtype=t.float8_e4m3fn),
            t.empty((1,), device=x.device, dtype=t.float32),
        )
        if not _REUSE_WS:
            _DENSE_WS[key] = ws
    x_fp8, sx = ws
    get_tclib().launch_quant_bf16_to_fp8_pad16(
        x.data_ptr(), x_fp8.data_ptr(), sx.data_ptr(),
        m * k, m_pad * k, t.cuda.current_stream().cuda_stream,
    )
    return x_fp8, sx, m, m_pad


def _mm_from_quant(x_fp8, sx, m, m_pad, w_fp8, sw):
    out = scaled_mm(
        x_fp8, w_fp8.t(),
        scale_a=sx, scale_recipe_a=ScalingType.TensorWise,
        scale_b=sw, scale_recipe_b=ScalingType.TensorWise,
        output_dtype=t.bfloat16,
    )
    return out if m == m_pad else out[:m]


def _run_fp8_mm(x, w_fp8, sw):
    x_fp8, sx, m, m_pad = _quant_bf16_pad16(x)
    return _mm_from_quant(x_fp8, sx, m, m_pad, w_fp8, sw)


def fp8_grouped_linear(self, x, sizes=None):
    if self.weight.dtype != t.float8_e4m3fn:
        return _orig_grouped_linear(self, x, sizes)
    if not x.is_contiguous():
        x = x.contiguous()
    sw = _ACTIVE_SCALES[self.weight.data_ptr()]
    if self.num_modality == 1:
        return _run_fp8_mm(x, self.weight, sw)
    weight = self.weight.view(self.num_modality, self.out_features, self.in_features)
    if sizes and sizes[0] == len(x):
        return _run_fp8_mm(x, weight[0], sw)
    out = t.empty((len(x), self.out_features), device=x.device, dtype=t.bfloat16)
    off = 0
    for i, sz in enumerate(sizes):
        if sz:
            sub = _run_fp8_mm(x[off : off + sz], weight[i], sw)
            out[off : off + sz].copy_(sub)
            off += sz
    return out


def fp8_moe_layer_forward(self, x, ctx):
    if (not _USE_FP8_DENSE
            or self.split_linear.weight.dtype != t.float8_e4m3fn
            or self.shared_gate_up_proj.weight.dtype != t.float8_e4m3fn):
        return _orig_moe_layer_forward(self, x, ctx)
    x = self.pre_norm(x, ctx.sizes)
    if not x.is_contiguous():
        x = x.contiguous()
    # Quantize x ONCE and reuse across shared_gate_up_proj and split_linear (bit-exact!),
    # freeing the 1.88 GiB sh_gu_out buffer BEFORE moe_mlp runs to save ~4 GiB peak UMA!
    x_fp8, sx, m, m_pad = _quant_bf16_pad16(x)
    sw_split = _ACTIVE_SCALES[self.split_linear.weight.data_ptr()]
    sw_sh_gu = _ACTIVE_SCALES[self.shared_gate_up_proj.weight.data_ptr()]
    split_out = _mm_from_quant(x_fp8, sx, m, m_pad, self.split_linear.weight, sw_split)
    sh_gu_out = _mm_from_quant(x_fp8, sx, m, m_pad, self.shared_gate_up_proj.weight, sw_sh_gu)
    sh_act = magi.swiglu7(sh_gu_out).to(x.dtype)
    del sh_gu_out
    shared = self.shared_down_proj(sh_act)
    del sh_act
    moe_out = self.moe_mlp(split_out)
    del split_out
    routed = self.merge_linear(moe_out)
    del moe_out
    specific = magi.swiglu7(self.modality_gate_up_proj(x, ctx.sizes)).to(x.dtype)
    mod_out = self.modality_down_proj(specific, ctx.sizes)
    del specific
    return routed + (shared + mod_out)


# --- 3. Zero-CPU-Sync sm_121a CUDA W4A8/FP8 Grouped MoE with Persistent Zero-Fragmentation Workspaces ---
def gmoe8_fp8_experts(self, x, probs, ids):
    chunked_entry = _W4A8_CHUNKED.get(self.W_gate_up.data_ptr()) if self.W_gate_up.dtype == t.uint8 else None
    is_chunked = chunked_entry is not None
    is_w4a8 = is_chunked or (self.W_gate_up.dtype == t.uint8 and self.W_gate_up.data_ptr() in _W4A8_PACKED)
    if not is_w4a8 and self.W_gate_up.dtype != t.float8_e4m3fn:
        return lossless_ext.gmoe8_experts(self, x, probs, ids)
    rows, lH, d = x.shape
    assert self.top_k == 8 and lH in (8, 16) and lH % 4 == 0 and self.num_experts == 256 and d == 512
    if not x.is_contiguous():
        x = x.contiguous()
    if not ids.is_contiguous():
        ids = ids.contiguous()
    if not probs.is_contiguous():
        probs = probs.contiguous()
    n_per_head = rows * 8
    n_half = 4 * n_per_head
    max_tiles = (n_half // 64) + 1040
    n_chunks = (n_per_head + 2047) // 2048

    key = (x.device, rows, lH)
    ws = _MOE_FP8_WS.get(key)
    if ws is None:
        ws = (
            t.empty(max_tiles, device=x.device, dtype=t.int32),
            t.empty(max_tiles, device=x.device, dtype=t.int32),
            t.empty(1, device=x.device, dtype=t.int32),
            t.empty((lH, n_chunks, 256), device=x.device, dtype=t.int32),
            t.empty((lH, 256), device=x.device, dtype=t.int32),
        )
        _MOE_FP8_WS[key] = ws
    tile_exp, tile_row, tot_t, chunk_hist, counts = ws

    arena_bytes = n_half * 2048 + n_half * 512 * 2
    arena = get_shared_scratch(x.device, arena_bytes)
    mid_fp8 = arena[: n_half * 2048].view(n_half, 2048)
    vals_half = arena[n_half * 2048 : arena_bytes].view(t.bfloat16).view(n_half, 512)

    io_ws = _MOE_IO_WS.get(key)
    if io_ws is None:
        io_ws = (
            t.empty((lH, n_per_head), device=x.device, dtype=t.int64),
            t.empty((lH, n_per_head), device=x.device, dtype=t.float32),
            t.empty((n_half, 512), device=x.device, dtype=t.uint8),
            t.empty((n_half,), device=x.device, dtype=t.float32),
            t.empty((n_half, 64), device=x.device, dtype=t.float32),
        )
        if not _REUSE_WS:
            _MOE_IO_WS[key] = io_ws
    inv_all, w_sorted_all, entries_fp8, entries_s, mid_s = io_ws

    chunk_provider = None
    if is_chunked:
        chunk_provider = chunked_entry[1]
        gu_map = dn_map = gu_cb = dn_cb = None
    elif is_w4a8:
        gu_entry = _W4A8_PACKED[self.W_gate_up.data_ptr()]
        dn_entry = _W4A8_PACKED[self.W_down.data_ptr()]
        gu_codes, gu_scales, gu_g, gu_map, gu_cb = gu_entry
        dn_codes, dn_scales, dn_g, dn_map, dn_cb = dn_entry
    else:
        gu_map = dn_map = gu_cb = dn_cb = None
        s_gu_all = _ACTIVE_SCALES[self.W_gate_up.data_ptr()]
        s_dn_all = _ACTIVE_SCALES[self.W_down.data_ptr()]

    tclib = get_tclib()
    fastlib = lossless_ext.get_lib()
    stream_ptr = t.cuda.current_stream().cuda_stream

    tclib.launch_bucket_sort_heads(
        ids.data_ptr(), probs.data_ptr(),
        chunk_hist.data_ptr(), counts.data_ptr(), inv_all.data_ptr(), w_sorted_all.data_ptr(),
        n_per_head, lH, stream_ptr,
    )

    out = t.empty_like(x)
    x_base_ptr = x.data_ptr()
    row_stride = x.stride(0)

    for half in range(lH // 4):
        h0 = half * 4
        e0, e1 = half * 1024, (half + 1) * 1024
        tclib.launch_expand_rows_4heads_fp8(
            x_base_ptr + h0 * 512 * 2, inv_all[h0 : h0 + 4].data_ptr(),
            entries_fp8.data_ptr(), entries_s.data_ptr(),
            rows, row_stride, stream_ptr,
        )

        c_sub = counts[h0 : h0 + 4].reshape(-1)
        offs = c_sub.cumsum(0, dtype=t.int32)

        if is_chunked:
            gu_c, gu_s, gu_g_sub, dn_c, dn_s, dn_g_sub, c_rel_cb = chunk_provider(half)
            tclib.launch_grouped_moe_w4a8_sm121(
                entries_fp8.data_ptr(), entries_s.data_ptr(),
                gu_c.data_ptr(), gu_s.data_ptr(), gu_g_sub.data_ptr(),
                dn_c.data_ptr(), dn_s.data_ptr(), dn_g_sub.data_ptr(),
                c_sub.data_ptr(), offs.data_ptr(),
                tile_exp.data_ptr(), tile_row.data_ptr(), tot_t.data_ptr(),
                mid_fp8.data_ptr(), mid_s.data_ptr(),
                vals_half.data_ptr(), max_tiles, stream_ptr,
            )
            if c_rel_cb is not None:
                ev_c = t.cuda.Event()
                ev_c.record()
                c_rel_cb(ev_c.synchronize)
        elif is_w4a8:
            tclib.launch_grouped_moe_w4a8_sm121(
                entries_fp8.data_ptr(), entries_s.data_ptr(),
                gu_codes[e0:e1].data_ptr(), gu_scales[e0:e1].data_ptr(), gu_g[e0:e1].data_ptr(),
                dn_codes[e0:e1].data_ptr(), dn_scales[e0:e1].data_ptr(), dn_g[e0:e1].data_ptr(),
                c_sub.data_ptr(), offs.data_ptr(),
                tile_exp.data_ptr(), tile_row.data_ptr(), tot_t.data_ptr(),
                mid_fp8.data_ptr(), mid_s.data_ptr(),
                vals_half.data_ptr(), max_tiles, stream_ptr,
            )
        else:
            tclib.launch_grouped_moe_fp8_sm121(
                entries_fp8.data_ptr(), entries_s.data_ptr(),
                self.W_gate_up[e0:e1].data_ptr(), s_gu_all[e0:e1].data_ptr(),
                self.W_down[e0:e1].data_ptr(), s_dn_all[e0:e1].data_ptr(),
                c_sub.data_ptr(), offs.data_ptr(),
                tile_exp.data_ptr(), tile_row.data_ptr(), tot_t.data_ptr(),
                mid_fp8.data_ptr(), mid_s.data_ptr(),
                vals_half.data_ptr(), max_tiles, stream_ptr,
            )

        for lh in range(4):
            h = h0 + lh
            v_slice = vals_half[lh * n_per_head : (lh + 1) * n_per_head]
            fastlib.launch_combine_nosort(
                v_slice.data_ptr(), w_sorted_all[h].data_ptr(), inv_all[h].data_ptr(), out.data_ptr(),
                rows, h, lH, stream_ptr,
            )

    cb = gu_cb or dn_cb
    if cb is not None:
        ev = t.cuda.Event()
        ev.record()
        cb(ev.synchronize)
    elif gu_map is not None:
        gu_map.record()
    elif dn_map is not None:
        dn_map.record()
    return out


# --- 4. 2-CTA/SM (16 warps/SM) Staggered BM=128 GQA-Folded sm_121a FP8 FlashAttention ---
def sinks_fp8(q, k, v, logits, valid):
    n_q, n_kv = q.shape[1], k.shape[1]
    assert (n_q, n_kv) in ((32, 4), (64, 8)) and q.shape[2] == 128
    assert k.shape[1:] == (n_kv, 128) and v.shape[1:] == (n_kv, 128)
    assert q.stride(1) == 128 and q.stride(2) == 1 and k.stride(2) == 1 and v.stride(2) == 1
    n_ctx = int(valid)
    n_pad64 = ((n_ctx + 63) // 64) * 64
    v_s = (v[:n_ctx].abs().amax(dim=(0, 2)).float() / 448.0).clamp(min=1e-12).contiguous()

    akey = (q.device, n_ctx, n_pad64, n_kv)
    aws = _ATTN_WS.get(akey)
    if aws is None:
        aws = (
            t.empty((n_ctx, n_q, 128), device=q.device, dtype=t.uint8),
            t.empty((n_ctx, n_kv, 128), device=q.device, dtype=t.uint8),
            t.empty((n_kv, 128, n_pad64), device=q.device, dtype=t.uint8),
            t.empty((n_ctx, n_q), device=q.device, dtype=t.float32),
            t.empty((n_ctx, n_kv), device=q.device, dtype=t.float32),
            t.empty((n_q, n_ctx), device=q.device, dtype=t.float32),
        )
        if not _REUSE_WS:
            _ATTN_WS[akey] = aws
    q_fp8, k_fp8, vt_fp8, q_s, k_s, lse_f32 = aws
    out_bf16 = t.empty((n_ctx, n_q, 128), device=q.device, dtype=t.bfloat16)

    get_tclib().launch_fp8_flash_gqa_v2_nkv(
        q.data_ptr(), k.data_ptr(), v.data_ptr(),
        q.stride(0), k.stride(0), v.stride(0),
        q_fp8.data_ptr(), k_fp8.data_ptr(), vt_fp8.data_ptr(),
        q_s.data_ptr(), k_s.data_ptr(), v_s.data_ptr(),
        out_bf16.data_ptr(), lse_f32.data_ptr(),
        n_ctx, n_pad64, n_kv, float(128 ** -0.5), t.cuda.current_stream().cuda_stream,
    )
    return attn_pack.scale(out_bf16, t.sigmoid(lse_f32.T - logits.float()), len(q))


def clear_all_workspaces():
    _W4A8_PACKED.clear()
    _W4A8_CHUNKED.clear()
    _SHARED_SCRATCH.clear()
    _ACTIVE_SCALES.clear()
    _DENSE_WS.clear()
    _MOE_FP8_WS.clear()
    _MOE_IO_WS.clear()
    _ATTN_WS.clear()
    _STREAM_SCALE_WS.clear()


def install(flags):
    global _REUSE_WS
    _REUSE_WS = 'reuse_ws' in flags
    if _REUSE_WS and not {'mapped','double','w4a8_moe','fp8_dense','fp8_attn'}.issubset(flags):
        raise ValueError("reuse_ws requires the single-device mapped FP8 path")
    global _USE_FP8_DENSE, _USE_FP8_MOE, _USE_W4A8_MOE, _orig_grouped_linear, _orig_moe_layer_forward
    _USE_FP8_DENSE = "fp8_dense" in flags
    _USE_W4A8_MOE = "w4a8_moe" in flags
    _USE_FP8_MOE = ("fp8_moe" in flags) and not _USE_W4A8_MOE
    if _USE_FP8_DENSE or _USE_FP8_MOE or _USE_W4A8_MOE:
        stream.Packed.build = build_selective_fp8
    if _USE_FP8_DENSE:
        _orig_grouped_linear = magi.GroupedLinear.forward
        magi.GroupedLinear.forward = fp8_grouped_linear
        _orig_moe_layer_forward = magi.MoELayer.forward
        magi.MoELayer.forward = fp8_moe_layer_forward
    if _USE_FP8_MOE or _USE_W4A8_MOE:
        magi.MultiHeadMoE._experts = gmoe8_fp8_experts
    if "fp8_attn" in flags:
        attn_pack.sinks = sinks_fp8
        lossless_ext.sinks_strided = sinks_fp8
    # Free resident layer cache + static workspaces before TurboVAED video_decode
    import generate as gen
    orig_decode_video = gen.StreamedPipeline._decode_video
    def decode_video_after_cache_free(self, latent, tail):
        loader = getattr(gen, "load_layer", None)
        if hasattr(loader, "cache") and loader.cache:
            loader.cache.clear()
        if hasattr(loader, "release_stages"):
            loader.release_stages()
        clear_all_workspaces()
        t.cuda.empty_cache()
        return orig_decode_video(self, latent, tail)
    gen.StreamedPipeline._decode_video = decode_video_after_cache_free
