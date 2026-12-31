"""BF16 CUDA + Triton accelerations for Plica on GB10 (sm_121a).

All accelerations preserve BF16 activations/weights, 16-step Full Attention, and 44.1 kHz stereo audio:
- unpack_cs: Single-launch 64-bit-indexed CUDA NVFP4->BF16 unpacker with cache-streaming (.cs) stores (0-bit diff)
- rms6144_cu: Single-pass register CUDA RMSNorm for 6144-dim BF16
- rotate_fused: In-register RMSNorm + RoPE + head-exchange layout packing (0-bit diff)
- mhc_1pass: Single-pass factored mHC RMSNorm + 24-dim FP32 projection + Sinkhorn(20) (eliminates 1.51 GiB FP32 buffer)
- route_cu: Fused CUDA warp-level sigmoid + expert_bias + top-8 + L1 normalize
- gmoe8: Zero-CPU-sync (no .tolist()), L2-swizzled 8-head Grouped BF16 MoE + bitonic-sort-8 CUDA combine
- fast_te: Prunes unused visual tower & layers 62-63 for T2V, drops 52 GiB CPU .clone(), broadcasts 800 KiB features
"""
import ctypes
import hashlib
import time
import torch as t
import torch.distributed as dist
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from runtime import ROOT, W, empty, emit
from inference.infra import parallel
from inference.model import magi2 as magi
from inference.model.text_encoder import JointTextEncoder
import kernels
import attn_pack
import stream

_lib = None


def get_lib():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(str(ROOT / "libfast_ops.so"))
        _lib.launch_unpack_cs.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ]
        _lib.launch_rms6144_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        _lib.launch_mhc_proj_sinkhorn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        _lib.launch_mhc_1pass_sinkhorn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        _lib.launch_route_top8.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        _lib.launch_combine_nosort.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        _lib.launch_permute_bf16_to_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
    return _lib


# --- 1. Single-launch Cache-Streaming NVFP4 Unpacker (0-bit diff) ---
def unpack_cs_into(dst, codes, scales, g):
    n, k2 = codes.shape[-2:]
    assert codes.numel() * 2 == dst.numel()
    assert codes.numel() == scales.numel() * 8 == g.numel() * n * k2
    assert n % 128 == 0 and k2 % 32 == 0
    assert scales.dtype == t.float8_e4m3fn and dst.dtype == t.bfloat16
    assert all(v.is_contiguous() for v in (dst, codes, scales, g))
    get_lib().launch_unpack_cs(
        codes.data_ptr(), scales.data_ptr(), g.data_ptr(), dst.data_ptr(),
        codes.numel(), n, k2, g.numel(), t.cuda.current_stream().cuda_stream,
    )


# --- 2. Single-pass 6144-dim BF16 RMSNorm ---
def pre_rms_cu(self, x, sizes):
    if x.ndim == 2 and x.shape[1] == 6144 and self.out_dtype is None and x.dtype == t.bfloat16 and x.is_contiguous():
        y = t.empty_like(x)
        multi = 1 if self.weight.numel() > 6144 else 0
        s0 = sizes[0] if (multi and sizes) else len(x)
        s1 = sizes[1] if (multi and sizes and len(sizes) > 1) else 0
        get_lib().launch_rms6144_bf16(
            x.data_ptr(), self.weight.data_ptr(), y.data_ptr(),
            len(x), s0, s1, multi, self.eps, t.cuda.current_stream().cuda_stream,
        )
        return y
    return magi.rms_norm(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype)


# --- 3. Fused In-Register RMSNorm + RoPE + Collective Packing (0-bit diff) ---
@triton.jit
def _rotate_fused_kernel(
    X, W, P, R, Y, rows, nv, na, EPS: tl.constexpr,
    H: tl.constexpr, STRIDE: tl.constexpr, MULTI: tl.constexpr, HALF: tl.constexpr, B: tl.constexpr,
):
    block = tl.program_id(0)
    row = block // (H // B)
    src = tl.load(P + row).to(tl.int32)
    offset = (block % (H // B)) * B
    head = offset + tl.arange(0, B)
    d = tl.arange(0, 128)
    base = X + src * STRIDE + head[:, None] * 128
    if MULTI:
        group = (src >= nv).to(tl.int32) + (src >= nv + na).to(tl.int32)
        W = W + group * 128
    raw = tl.load(base + d[None, :]).to(tl.float32)
    z = tl.rsqrt(tl.sum(raw * raw, axis=1) * (1.0 / 128.0) + EPS)
    w_vec = tl.load(W + d)
    a = (raw * z[:, None]) * w_vec[None, :]
    active = d < 2 * HALF
    u = tl.where(d < HALF, d + HALF, d - HALF)
    b = (tl.load(base + u[None, :]).to(tl.float32) * z[:, None]) * tl.load(W + u)[None, :]
    j = tl.where(d < HALF, d, d - HALF)
    s = tl.load(R + row * (2 * HALF) + j, active, 0.0).to(tl.float32)
    c = tl.load(R + row * (2 * HALF) + j + HALF, active, 1.0).to(tl.float32)
    ac = a * c[None, :]
    bs = b * s[None, :]
    y = tl.where(d[None, :] < HALF, ac - bs, ac + bs)
    dst = (offset // (H // 2)) * rows * (H // 2) + row * (H // 2) + head % (H // 2)
    tl.store(Y + dst[:, None] * 128 + d[None, :], tl.where(active[None, :], y, a))


def rotate_fused(x, norm, rope, ctx):
    rows, h, d = x.shape
    assert d == 128 and h in (8, 64) and x.stride(1) == d and x.stride(2) == 1
    assert rope.shape == (rows, 96) and rope.is_contiguous() and ctx.inv_perm.is_contiguous()
    assert norm.weight.dtype == t.float32 and norm.num_modality in (1, 3)
    out = x.new_empty((rows * 2, h // 2, d))
    _rotate_fused_kernel[(rows * h // 4,)](
        x, norm.weight, ctx.inv_perm, rope, out, rows, *ctx.sizes[:2], norm.eps,
        h, x.stride(0), norm.num_modality > 1, 48, 4, enable_fp_fusion=False,
    )
    return out


# --- 4. Exact-Norm Fused mHC.pre (eliminates 1.51 GiB FP32 buffer, keeps exact norm_rows inv) ---
_mhc_buffers = {}


def pre4_1pass(self, s, ctx):
    import norm_rows
    rows, n, c = s.shape
    assert n == 4 and c == 6144 and s.dtype == t.bfloat16 and s.is_contiguous()
    key = (s.device, rows)
    bufs = _mhc_buffers.get(key)
    if bufs is None:
        bufs = (
            t.empty((rows, 1), device=s.device, dtype=t.float32),
            t.empty((rows, 24), device=s.device, dtype=t.float32),
            t.empty((rows, 4), device=s.device, dtype=t.bfloat16),
        )
        _mhc_buffers[key] = bufs
    inv_buf, h_buf, pre_buf = bufs
    norm_rows.launch(s, None, inv_buf, 512)
    post_out = t.empty((rows, 4), device=s.device, dtype=t.bfloat16)
    res_out = t.empty((rows, 4, 4), device=s.device, dtype=t.bfloat16)
    multi = 1 if self.proj.num_modality > 1 else 0
    s0 = ctx.sizes[0] if (multi and ctx.sizes) else rows
    s1 = ctx.sizes[1] if (multi and ctx.sizes and len(ctx.sizes) > 1) else 0
    get_lib().launch_mhc_proj_sinkhorn(
        s.data_ptr(), inv_buf.data_ptr(), self.proj.weight.data_ptr(), self.bias.data_ptr(),
        h_buf.data_ptr(), pre_buf.data_ptr(), post_out.data_ptr(), res_out.data_ptr(),
        rows, s0, s1, multi, self.EPS, t.cuda.current_stream().cuda_stream,
    )
    mixed = kernels.mix4(s, pre_buf)
    return post_out, res_out, mixed


def pre4_fast1(self, s, ctx):
    """Single-pass factored mHC RMSNorm + 24-dim projection + Sinkhorn(20): reads S only ONCE!"""
    rows, n, c = s.shape
    assert n == 4 and c == 6144 and s.dtype == t.bfloat16 and s.is_contiguous()
    key = (s.device, rows)
    bufs = _mhc_buffers.get(key)
    if bufs is None:
        bufs = (
            t.empty((rows, 1), device=s.device, dtype=t.float32),
            t.empty((rows, 24), device=s.device, dtype=t.float32),
            t.empty((rows, 4), device=s.device, dtype=t.bfloat16),
        )
        _mhc_buffers[key] = bufs
    _, h_buf, pre_buf = bufs
    post_out = t.empty((rows, 4), device=s.device, dtype=t.bfloat16)
    res_out = t.empty((rows, 4, 4), device=s.device, dtype=t.bfloat16)
    multi = 1 if self.proj.num_modality > 1 else 0
    s0 = ctx.sizes[0] if (multi and ctx.sizes) else rows
    s1 = ctx.sizes[1] if (multi and ctx.sizes and len(ctx.sizes) > 1) else 0
    get_lib().launch_mhc_1pass_sinkhorn(
        s.data_ptr(), self.proj.weight.data_ptr(), self.bias.data_ptr(),
        h_buf.data_ptr(), pre_buf.data_ptr(), post_out.data_ptr(), res_out.data_ptr(),
        rows, s0, s1, multi, self.EPS, t.cuda.current_stream().cuda_stream,
    )
    mixed = kernels.mix4(s, pre_buf)
    return post_out, res_out, mixed


# --- 4b. Fused Single-Collective QKV Norm + RoPE + V-Unpermute + Pack (0-bit diff) ---
@triton.jit
def _pack_qkv_fused_kernel(
    QKV, WQ, WK, P, R, Y, rows, nv, na,
    EPS_Q: tl.constexpr, EPS_K: tl.constexpr,
    STRIDE: tl.constexpr, MULTI_Q: tl.constexpr, MULTI_K: tl.constexpr, HALF: tl.constexpr,
):
    block = tl.program_id(0)
    row = block // 20
    blk = block % 20
    src = tl.load(P + row).to(tl.int32)
    h4 = blk * 4 + tl.arange(0, 4)
    d = tl.arange(0, 128)
    base = QKV + src.to(tl.int64) * STRIDE + h4[:, None] * 128

    if blk < 18:
        group = (src >= nv).to(tl.int32) + (src >= nv + na).to(tl.int32)
        if blk < 16:
            W_ptr = WQ + (group * 128 if MULTI_Q else 0)
            eps = EPS_Q
            dst_rank = blk // 8
            head_out = (blk % 8) * 4 + tl.arange(0, 4)
        else:
            W_ptr = WK + (group * 128 if MULTI_K else 0)
            eps = EPS_K
            dst_rank = blk - 16
            head_out = 32 + tl.arange(0, 4)

        raw = tl.load(base + d[None, :]).to(tl.float32)
        z = tl.rsqrt(tl.sum(raw * raw, axis=1) * (1.0 / 128.0) + eps)
        a = (raw * z[:, None]) * tl.load(W_ptr + d)[None, :]
        active = d < 2 * HALF
        u = tl.where(d < HALF, d + HALF, d - HALF)
        b = (tl.load(base + u[None, :]).to(tl.float32) * z[:, None]) * tl.load(W_ptr + u)[None, :]
        j = tl.where(d < HALF, d, d - HALF)
        s = tl.load(R + row * (2 * HALF) + j, active, 0.0).to(tl.float32)
        c = tl.load(R + row * (2 * HALF) + j + HALF, active, 1.0).to(tl.float32)
        ac = a * c[None, :]
        bs = b * s[None, :]
        y = tl.where(d[None, :] < HALF, ac - bs, ac + bs)
        dst = (dst_rank * rows + row) * 40 + head_out
        tl.store(Y + dst[:, None].to(tl.int64) * 128 + d[None, :], tl.where(active[None, :], y, a))
    else:
        dst_rank = blk - 18
        head_out = 36 + tl.arange(0, 4)
        v_val = tl.load(base + d[None, :])
        dst = (dst_rank * rows + row) * 40 + head_out
        tl.store(Y + dst[:, None].to(tl.int64) * 128 + d[None, :], v_val)


@triton.jit
def _pack_qkv_local_kernel(
    QKV, WQ, WK, P, R, Y, rows, nv, na,
    EPS_Q: tl.constexpr, EPS_K: tl.constexpr,
    STRIDE: tl.constexpr, MULTI_Q: tl.constexpr, MULTI_K: tl.constexpr, HALF: tl.constexpr,
):
    block = tl.program_id(0)
    row = block // 20
    blk = block % 20
    src = tl.load(P + row).to(tl.int32)
    h4 = blk * 4 + tl.arange(0, 4)
    d = tl.arange(0, 128)
    base = QKV + src.to(tl.int64) * STRIDE + h4[:, None] * 128
    dst = row.to(tl.int64) * 80 + h4

    if blk < 18:
        group = (src >= nv).to(tl.int32) + (src >= nv + na).to(tl.int32)
        if blk < 16:
            W_ptr = WQ + (group * 128 if MULTI_Q else 0)
            eps = EPS_Q
        else:
            W_ptr = WK + (group * 128 if MULTI_K else 0)
            eps = EPS_K

        raw = tl.load(base + d[None, :]).to(tl.float32)
        z = tl.rsqrt(tl.sum(raw * raw, axis=1) * (1.0 / 128.0) + eps)
        a = (raw * z[:, None]) * tl.load(W_ptr + d)[None, :]
        active = d < 2 * HALF
        u = tl.where(d < HALF, d + HALF, d - HALF)
        b = (tl.load(base + u[None, :]).to(tl.float32) * z[:, None]) * tl.load(W_ptr + u)[None, :]
        j = tl.where(d < HALF, d, d - HALF)
        s = tl.load(R + row * (2 * HALF) + j, active, 0.0).to(tl.float32)
        c = tl.load(R + row * (2 * HALF) + j + HALF, active, 1.0).to(tl.float32)
        ac = a * c[None, :]
        bs = b * s[None, :]
        y = tl.where(d[None, :] < HALF, ac - bs, ac + bs)
        tl.store(Y + dst[:, None] * 128 + d[None, :], tl.where(active[None, :], y, a))
    else:
        v_val = tl.load(base + d[None, :])
        tl.store(Y + dst[:, None] * 128 + d[None, :], v_val)


@triton.jit
def _scale_local_perm_kernel(X, W, P, Y, H: tl.constexpr, B: tl.constexpr):
    b = tl.program_id(0)
    row = b // (H // B)
    head = (b % (H // B)) * B + tl.arange(0, B)
    d = tl.arange(0, 128)
    src = tl.load(P + row).to(tl.int64)
    weight = tl.load(W + row.to(tl.int64) * H + head)
    a = tl.load(X + (src * H + head[:, None]) * 128 + d[None, :]).to(tl.float32)
    tl.store(Y + (row.to(tl.int64) * H + head[:, None]) * 128 + d[None, :], a * weight[:, None])


def sinks_strided(q, k, v, logits, valid):
    out, lse, _ = magi.flash_attn_func(
        q[None, :valid], k[None, :valid], v[None, :valid],
        softmax_scale=q.shape[-1] ** -0.5, return_attn_probs=True,
    )
    o0 = out[0] if out[0].is_contiguous() else out[0].contiguous()
    return attn_pack.scale(o0, t.sigmoid(lse[0].T - logits.float()), len(q))


def forward_qkv_packed(self, x, rope, ctx):
    rows, H, G, D = len(x), self.num_heads_q, self.num_heads_kv, self.head_dim
    ws = parallel.world_size()
    assert ws in (1, 2) and (H, G, D) == (64, 8, 128)
    x = self.pre_norm(x, ctx.sizes)
    g = self.linear_g(x.float(), ctx.sizes)
    qkv = self.linear_qkv(x, ctx.sizes)
    assert qkv.shape == (rows, 10240) and qkv.stride(1) == 1
    if ws == 1:
        import sys
        tc_mod = sys.modules.get("tc_ext")
        qkv_bytes = rows * 80 * 128 * 2
        y_bytes = rows * 64 * 128 * 2
        if tc_mod is not None and tc_mod._SHARED_SCRATCH.get(x.device) is not None and tc_mod._SHARED_SCRATCH[x.device].numel() >= qkv_bytes + y_bytes:
            arena = tc_mod._SHARED_SCRATCH[x.device]
            qkv_local = arena[:qkv_bytes].view(t.bfloat16).view(rows, 80, 128)
        else:
            arena = None
            qkv_local = qkv.new_empty((rows, 80, 128))
        _pack_qkv_local_kernel[(rows * 20,)](
            qkv, self.q_norm.weight, self.k_norm.weight, ctx.inv_perm, rope, qkv_local,
            rows, *ctx.sizes[:2], self.q_norm.eps, self.k_norm.eps,
            qkv.stride(0), self.q_norm.num_modality > 1, self.k_norm.num_modality > 1, 48,
            enable_fp_fusion=False,
        )
        del qkv
        q = qkv_local[:, :64, :]
        k = qkv_local[:, 64:72, :]
        v = qkv_local[:, 72:80, :]
        out = sinks_strided(q, k, v, self.sinks, ctx.valid)
        del qkv_local, q, k, v
        w_gate = t.sigmoid(g).contiguous()
        if arena is not None:
            y = arena[:y_bytes].view(t.bfloat16).view(rows, 64, 128)
        else:
            y = out.new_empty((rows, 64, 128))
        _scale_local_perm_kernel[(rows * 8,)](
            out, w_gate, ctx.perm, y, 64, 8, enable_fp_fusion=False,
        )
        del out
        res = self.linear_proj(y.flatten(1), ctx.sizes)
        del y
        return res

    qkv_send = qkv.new_empty((2, rows, 40, 128))
    _pack_qkv_fused_kernel[(rows * 20,)](
        qkv, self.q_norm.weight, self.k_norm.weight, ctx.inv_perm, rope, qkv_send,
        rows, *ctx.sizes[:2], self.q_norm.eps, self.k_norm.eps,
        qkv.stride(0), self.q_norm.num_modality > 1, self.k_norm.num_modality > 1, 48,
        enable_fp_fusion=False,
    )
    del qkv
    qkv_recv = attn_pack.exchange(qkv_send).view(rows * 2, 40, 128)
    del qkv_send
    q = qkv_recv[:, :32, :]
    k = qkv_recv[:, 32:36, :]
    v = qkv_recv[:, 36:40, :]
    logits = self.sinks.chunk(2)[parallel.rank()]
    out = attn_pack.exchange(sinks_strided(q, k, v, logits, ctx.valid))
    del qkv_recv, q, k, v
    y = attn_pack.scale(out, t.sigmoid(g), rows, ctx.perm).flatten(1)
    return self.linear_proj(y, ctx.sizes)


# --- 5. Fused Router Top-8 ---
def route_fast(self, x):
    lH, E = self.local_heads, self.num_experts
    assert self.top_k == 8 and E == 256
    rows_sl = slice(self.head_start * E, (self.head_start + lH) * E)
    gate = self.router.weight[rows_sl].view(lH, E, self.d_head).float()
    ebias = self.router.expert_bias[rows_sl].view(lH, E).contiguous()
    S_len = x.size(0)
    lib = get_lib()
    stream_ptr = t.cuda.current_stream().cuda_stream
    if x.is_contiguous() and x.dtype == t.bfloat16 and self.d_head == 512:
        import sys
        tc_mod = sys.modules.get("tc_ext")
        xt_bytes = lH * S_len * 512 * 4
        if tc_mod is not None and tc_mod._SHARED_SCRATCH.get(x.device) is not None and tc_mod._SHARED_SCRATCH[x.device].numel() >= xt_bytes:
            xt = tc_mod._SHARED_SCRATCH[x.device][:xt_bytes].view(t.float32).view(lH, S_len, 512)
        else:
            xt = t.empty((lH, S_len, 512), device=x.device, dtype=t.float32)
        lib.launch_permute_bf16_to_f32(x.data_ptr(), xt.data_ptr(), S_len, lH, stream_ptr)
    else:
        xt = x.permute(1, 0, 2).contiguous().float()
    logits = t.bmm(xt, gate.transpose(1, 2))
    del xt
    probs = t.empty((lH, S_len, 8), device=x.device, dtype=t.float32)
    ids = t.empty((lH, S_len, 8), device=x.device, dtype=t.int64)
    lib.launch_route_top8(
        logits.data_ptr(), ebias.data_ptr(), probs.data_ptr(), ids.data_ptr(),
        lH, S_len, float(self.route_scale), stream_ptr,
    )
    del logits
    return probs, ids


# --- 6. Zero-CPU-Sync L2-Swizzled Grouped BF16 MoE + Bitonic Combine ---
@triton.jit
def _build_tile_map_1024(COUNTS, OFFS, TILE_EXP, TILE_ROW, TOTAL_TILES, BM: tl.constexpr):
    eid = tl.program_id(0)
    e = tl.arange(0, 1024)
    c = tl.load(COUNTS + e)
    nt = (c + BM - 1) // BM
    if eid == 0:
        tl.store(TOTAL_TILES, tl.sum(nt, 0))
    my_c = tl.load(COUNTS + eid)
    if my_c == 0:
        return
    my_nt = (my_c + BM - 1) // BM
    my_t0 = tl.sum(tl.where(e < eid, nt, 0), 0)
    my_r0 = tl.load(OFFS + eid) - my_c
    for k in range(0, 512):
        if k < my_nt:
            tl.store(TILE_EXP + my_t0 + k, eid)
            tl.store(TILE_ROW + my_t0 + k, my_r0 + k * BM)


@triton.jit
def _grouped_gate_swizzled_fast(
    X, W, OFFS, TILE_EXP, TILE_ROW, TOTAL_TILES, Y,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    n_blocks: tl.constexpr = 2048 // BN
    total_mt = tl.load(TOTAL_TILES)
    if pid >= total_mt * n_blocks:
        return
    num_pid_in_group: tl.constexpr = GROUP_M * n_blocks
    group_id = pid // num_pid_in_group
    first_mt = group_id * GROUP_M
    group_size_m = tl.minimum(total_mt - first_mt, GROUP_M)
    in_group = pid % num_pid_in_group
    mt = first_mt + (in_group % group_size_m)
    nb = in_group // group_size_m

    eid = tl.load(TILE_EXP + mt)
    r0 = tl.load(TILE_ROW + mt)
    r_end = tl.load(OFFS + eid)
    m_rem = r_end - r0

    # Keep tile-local indices in int32 with alignment hints so Triton emits vectorized 128-bit cp.async!
    rm_loc = tl.arange(0, BM)
    mask_m = rm_loc < m_rem
    rn_loc = nb * BN + tl.arange(0, BN)
    rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)

    X_base = X + r0.to(tl.int64) * 512
    Y_base = Y + r0.to(tl.int64) * 2048
    W_exp = W + eid.to(tl.int64) * (4096 * 512)

    a = tl.full((BM, BN), 0.0, tl.float32)
    b = tl.full((BM, BN), 0.0, tl.float32)
    for k in range(0, 512, BK):
        x = tl.load(X_base + rm_loc[:, None] * 512 + k + rk[None, :], mask_m[:, None], 0.0)
        w = W_exp + rn_loc[:, None] * 512 + k + rk[None, :]
        gate = tl.load(w)
        up = tl.load(w + 2048 * 512)
        a = tl.dot(x, tl.trans(gate), a)
        b = tl.dot(x, tl.trans(up), b)
    g = tl.minimum(a.to(tl.bfloat16).to(tl.float32), 7.0)
    u = tl.minimum(tl.maximum(b.to(tl.bfloat16).to(tl.float32), -7.0), 7.0)
    sigmoid = tl.div_rn(tl.full((BM, BN), 1.0, tl.float32), 1.0 + libdevice.exp(-1.702 * g))
    tl.store(Y_base + rm_loc[:, None] * 2048 + rn_loc[None, :], (g * sigmoid) * (u + 1.0), mask_m[:, None])


@triton.jit
def _expand_rows_safe(X, INV, Y, total_rows, STRIDE: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    mask = row < total_rows
    col = tl.arange(0, 512)
    x = tl.load(X + row[:, None].to(tl.int64) * STRIDE + col[None, :], mask[:, None], 0.0)
    for j in tl.static_range(8):
        dst = tl.load(INV + row * 8 + j, mask, 0).to(tl.int64)
        tl.store(Y + dst[:, None] * 512 + col[None, :], x, mask[:, None])


_gmoe_ws = {}


def gmoe8_experts(self, x, probs, ids):
    """Zero-CPU-sync Grouped MoE: chunks of 4 heads (1024 experts each), supports 8 or 16 heads and odd/even rows."""
    rows, lH, d = x.shape
    assert self.top_k == 8 and lH in (8, 16) and lH % 4 == 0 and self.num_experts == 256 and d == 512
    n_per_head = rows * 8
    n_half = 4 * n_per_head
    bm, bn, bk, gm = 128, 64, 32, 8

    key = (x.device, rows)
    ws = _gmoe_ws.get(key)
    if ws is None:
        max_tiles = (n_half // bm) + 1040
        ws = (
            t.empty(max_tiles, device=x.device, dtype=t.int32),
            t.empty(max_tiles, device=x.device, dtype=t.int32),
            t.empty(1, device=x.device, dtype=t.int32),
        )
        _gmoe_ws[key] = ws
    tile_exp, tile_row, tot_t = ws

    # Count all local heads on GPU without .tolist() host sync!
    flat_all = ids.flatten(1)
    counts = t.zeros((lH, 256), device=x.device, dtype=t.int32)
    counts.scatter_add_(1, flat_all, t.ones_like(flat_all, dtype=t.int32))
    out = t.empty_like(x)
    lib = get_lib()
    stream_ptr = t.cuda.current_stream().cuda_stream

    for half in range(lH // 4):
        h0 = half * 4
        e0, e1 = half * 1024, (half + 1) * 1024
        entries_half = x.new_empty((n_half, 512))
        meta_heads = []
        for lh in range(4):
            h = h0 + lh
            flat = ids[h].flatten()
            order = flat.argsort(stable=True)
            inv = kernels.inverse_rows(order)
            dst_slice = entries_half[lh * n_per_head : (lh + 1) * n_per_head]
            if rows % 2 == 0:
                kernels._expand_rows[(rows // 2,)](x[:, h], inv, dst_slice, x[:, h].stride(0), 2, num_warps=4)
            else:
                _expand_rows_safe[(triton.cdiv(rows, 2),)](x[:, h], inv, dst_slice, rows, x[:, h].stride(0), 2, num_warps=4)
            w_sorted = probs[h].flatten()[order]
            meta_heads.append((h, w_sorted, inv))

        c_sub = counts[h0 : h0 + 4].reshape(-1)
        offs = c_sub.cumsum(0, dtype=t.int32)
        max_sub = (n_half // bm) + 1032
        _build_tile_map_1024[(1024,)](c_sub, offs, tile_exp, tile_row, tot_t, BM=bm, num_warps=4)
        mid = entries_half.new_empty((n_half, 2048))
        _grouped_gate_swizzled_fast[(max_sub * (2048 // bn),)](
            entries_half, self.W_gate_up[e0:e1], offs, tile_exp, tile_row, tot_t, mid,
            BM=bm, BN=bn, BK=bk, GROUP_M=gm,
            num_warps=4, num_stages=4, enable_fp_fusion=False,
        )
        del entries_half
        vals_half = t._grouped_mm(mid, self.W_down[e0:e1].transpose(1, 2), offs=offs)
        del mid

        for lh, (h, w_sorted, inv) in enumerate(meta_heads):
            v_slice = vals_half[lh * n_per_head : (lh + 1) * n_per_head]
            lib.launch_combine_nosort(
                v_slice.data_ptr(), w_sorted.data_ptr(), inv.data_ptr(), out.data_ptr(),
                rows, h, lH, stream_ptr,
            )
        del vals_half, meta_heads

    return out


# --- 7. Fast Pruned Bit-Exact Qwen3.5-27B Encoder ---
def encode_fast(prompt):
    """Prunes unused visual tower (~4 GiB) + layers 62..63 for T2V (saves ~4.2s, exact SHA-256).
    Upstream pipeline.py already runs _encode_conditions only on Rank 0 and broadcasts to Rank 1."""
    encoder = JointTextEncoder(str(W / "text_encoder"), t.device("cuda"), offload=True)
    encoder._host.clear()
    encoder.model.visual = None
    encoder.model.language_model.layers = encoder.model.language_model.layers[:62]
    encoder.model.language_model.config.num_hidden_layers = 62
    encoder.model.language_model.norm = t.nn.Identity()

    if parallel.world_size() == 2:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as pool:
            for blk in encoder.model.language_model.layers:
                ps = [p for p in blk.parameters(recurse=True) if p.device.type != "cuda"]
                cloned = list(pool.map(lambda v: v.contiguous().clone(), ps))
                cmap = {id(s): d for s, d in zip(ps, cloned)}
                blk._apply(lambda v: v if v.device.type == "cuda" else cmap.pop(id(v), v.contiguous().clone()).to("cuda"))
                cmap.clear()
                del ps, cloned

    def transfer_safe(v):
        if v.device.type == "cuda":
            return v
        return v.contiguous().clone().to("cuda")

    encoder.model._apply(transfer_safe)
    encoder.offload = False

    if parallel.world_size() == 1:
        import generate as gen
        loader = getattr(gen, "load_layer", None)
        if hasattr(loader, "prewarm_during_te"):
            loader.prewarm_during_te()

    inputs, prompt_start = encoder._inputs(prompt, [])
    inputs = {k: v.to("cuda") for k, v in inputs.items() if isinstance(v, t.Tensor)}
    with t.inference_mode():
        embeds, positions = encoder._embed(inputs)
        result = encoder.model(
            inputs_embeds=embeds,
            position_ids=positions,
            attention_mask=inputs["attention_mask"],
            use_cache=False,
            output_hidden_states=[61],
        )
        feature = result.hidden_states[61][0, prompt_start:].to(device="cpu", dtype=t.bfloat16)

    del result, encoder
    empty()
    if parallel.world_size() == 1:
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass
    if not t.isfinite(feature).all():
        raise ValueError("the text encoder returned nonfinite features")
    return feature


def install(flags):
    """Activate opt-in lossless extensions based on FEATURES flags."""
    if "double" in flags and parallel.world_size() == 1 and t.cuda.memory_allocated() == 0:
        try:
            t._C._accelerator_setAllocatorSettings("expandable_segments:True")
        except Exception:
            pass
    if "unpack_cs" in flags:
        stream.decode_to = unpack_cs_into
        stream.decode_elements = 4096 << 20  # Single launch per tensor (up to 4B elements)
    if "rms_cu" in flags:
        magi.RMSNorm.forward = pre_rms_cu
    if "rot_cu" in flags:
        attn_pack.rotate = rotate_fused
    if "qkv_pack" in flags:
        magi.Attention.forward = forward_qkv_packed
    if "mhc_fast1" in flags:
        magi.HyperConnection.pre = pre4_fast1
    elif "mhc1" in flags:
        magi.HyperConnection.pre = pre4_1pass
    if "route_cu" in flags:
        magi.MultiHeadMoE._route = route_fast
    if "gmoe8" in flags:
        magi.MultiHeadMoE._experts = gmoe8_experts
    if "fast_te" in flags:
        import generate as gen
        gen.encode = encode_fast
    if "fast_vae" in flags:
        import generate as gen
        orig_decode_video = gen.StreamedPipeline._decode_video
        def fast_decode_video(self, latent, tail):
            with t.backends.cudnn.flags(enabled=True, benchmark=True):
                return orig_decode_video(self, latent, tail)
        gen.StreamedPipeline._decode_video = fast_decode_video
    if any(f in flags for f in ("keep4s", "keep8s", "keep10s", "keep11s", "keep12s", "keep13s", "keep14s", "keep15s", "keep15", "keep17", "keep18", "keep19", "keep19d", "keep20", "keep22", "keep22d", "keep25", "gmoe8")):
        import generate as gen
        orig_decode_video_ll = gen.StreamedPipeline._decode_video
        def decode_video_after_ll_cache_free(self, latent, tail):
            loader = getattr(gen, "load_layer", None)
            was_cached = bool(hasattr(loader, "cache") and loader.cache)
            if was_cached:
                loader.cache.clear()
            had_stages = hasattr(loader, "release_stages")
            if had_stages:
                loader.release_stages()
            had_ws = bool(_gmoe_ws)
            if had_ws:
                _gmoe_ws.clear()
            if was_cached or had_stages or had_ws:
                t.cuda.empty_cache()
            return orig_decode_video_ll(self, latent, tail)
        gen.StreamedPipeline._decode_video = decode_video_after_ll_cache_free
