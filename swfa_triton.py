"""Sliding Window Flash Attention (SWFA) -- Triton forward + backward kernels.

Forward: one program per (query block, batch*head). For query block [r0, r1]
the key loop runs only over [r0 - wl, r1 + wr], so fully-outside blocks are
never loaded. That range is split by the corner check (Lemma 1) into a masked
left edge, a mask-free middle of fully-inside blocks, and a masked right edge,
so the hot loop carries no mask and no branch.

Backward: FA2-style. dK/dV kernel per key block loops over the query blocks
whose window reaches it; dQ kernel per query block loops over its key range.

Self-test (any CUDA GPU):
  python swfa_triton.py
Benchmark hook:
  python bench_window_attention.py --swfa swfa_triton:swfa_forward [--backward]
"""
import torch
import triton
import triton.language as tl

LOG2E = 1.44269504


@triton.jit
def _fwd_inner(acc, l_i, m_i, q, k_ptrs, v_ptrs, start, end, offs_m, offs_n,
               qk_scale, N, WL, WR, stride_n,
               MASKED: tl.constexpr, BLOCK_N: tl.constexpr):
    for start_n in range(start, end, BLOCK_N):
        cols = start_n + offs_n
        if MASKED:
            k = tl.load(k_ptrs + start_n * stride_n, mask=cols[None, :] < N, other=0.0)
        else:
            k = tl.load(k_ptrs + start_n * stride_n)
        qk = tl.dot(q, k) * qk_scale
        if MASKED:
            diff = cols[None, :] - offs_m[:, None]
            keep = (diff >= -WL) & (diff <= WR) & (cols[None, :] < N)
            qk = tl.where(keep, qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            # A row can have no valid key in an edge block; avoid (-inf) - (-inf)
            # but keep m_i = -inf so it is not mistaken for a real running max.
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        else:
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            m_use = m_new
        p = tl.math.exp2(qk - m_use[:, None])
        alpha = tl.math.exp2(m_i - m_use)
        l_i = l_i * alpha + tl.sum(p, 1)
        if MASKED:
            v = tl.load(v_ptrs + start_n * stride_n, mask=cols[:, None] < N, other=0.0)
        else:
            v = tl.load(v_ptrs + start_n * stride_n)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    return acc, l_i, m_i


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=w, num_stages=s)
        for bm, bn, w, s in [(128, 64, 4, 3), (128, 64, 8, 3), (128, 64, 4, 4),
                             (128, 128, 8, 3), (128, 32, 4, 4), (64, 64, 4, 3),
                             (64, 32, 4, 2)]
    ],
    key=["N", "WL", "WR", "HEAD_DIM"],
)
@triton.jit
def _swfa_fwd(Q, K, V, O, LSE, sm_scale, stride_qz, stride_kz, stride_h, stride_n,
              H, GROUP, N, WL, WR,
              HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    start_m = tl.program_id(0)
    bh = tl.program_id(1)
    # GQA: GROUP query heads share one K/V head.
    base = (bh // H) * stride_qz + (bh % H) * stride_h
    kv_base = (bh // H) * stride_kz + ((bh % H) // GROUP) * stride_h

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + base + offs_m[:, None] * stride_n + offs_d[None, :],
                mask=offs_m[:, None] < N, other=0.0)
    k_ptrs = K + kv_base + offs_n[None, :] * stride_n + offs_d[:, None]
    v_ptrs = V + kv_base + offs_n[:, None] * stride_n + offs_d[None, :]

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    qk_scale = sm_scale * 1.44269504  # fold log2(e) so we can use exp2

    # Key range the window reaches: [lo, hi). Fully-inside blocks (Lemma 1)
    # start at >= r1 - WL and end at <= r0 + WR, and must not run past N.
    r0 = start_m * BLOCK_M
    r1 = tl.minimum(r0 + BLOCK_M, N) - 1
    lo = (tl.maximum(r0 - WL, 0) // BLOCK_N) * BLOCK_N
    hi = tl.minimum(r1 + WR, N - 1) + 1
    mid_lo = (tl.maximum(r1 - WL, 0) + BLOCK_N - 1) // BLOCK_N * BLOCK_N
    mid_lo = tl.minimum(tl.maximum(mid_lo, lo), hi)
    mid_hi = tl.minimum((r0 + WR + 1) // BLOCK_N, N // BLOCK_N) * BLOCK_N
    mid_hi = tl.maximum(mid_hi, mid_lo)

    acc, l_i, m_i = _fwd_inner(acc, l_i, m_i, q, k_ptrs, v_ptrs, lo, mid_lo, offs_m, offs_n,
                               qk_scale, N, WL, WR, stride_n, True, BLOCK_N)
    acc, l_i, m_i = _fwd_inner(acc, l_i, m_i, q, k_ptrs, v_ptrs, mid_lo, mid_hi, offs_m, offs_n,
                               qk_scale, N, WL, WR, stride_n, False, BLOCK_N)
    acc, l_i, m_i = _fwd_inner(acc, l_i, m_i, q, k_ptrs, v_ptrs, mid_hi, hi, offs_m, offs_n,
                               qk_scale, N, WL, WR, stride_n, True, BLOCK_N)

    acc = acc / l_i[:, None]
    tl.store(LSE + bh * N + offs_m, m_i + tl.math.log2(l_i), mask=offs_m < N)
    tl.store(O + base + offs_m[:, None] * stride_n + offs_d[None, :],
             acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N)


_BWD_CONFIGS = [
    triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=w, num_stages=s)
    for bm, bn, w, s in [(64, 64, 4, 2), (64, 64, 4, 3), (64, 128, 8, 2), (128, 64, 8, 2),
                         (32, 64, 4, 2), (128, 128, 8, 2)]
]


@triton.jit
def _dkdv_inner(dk, dv, k, v, Q, DO, LSE, DELTA, q_base, bh, start, end, offs_n, offs_d,
                qk_scale, N, WL, WR, stride_n,
                MASKED: tl.constexpr, BLOCK_M: tl.constexpr):
    for start_m in range(start, end, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        q_off = q_base + offs_m[:, None] * stride_n + offs_d[None, :]
        if MASKED:
            row_ok = offs_m < N
            q = tl.load(Q + q_off, mask=row_ok[:, None], other=0.0)
            do = tl.load(DO + q_off, mask=row_ok[:, None], other=0.0)
            lse = tl.load(LSE + bh * N + offs_m, mask=row_ok, other=0.0)
            delta = tl.load(DELTA + bh * N + offs_m, mask=row_ok, other=0.0)
        else:
            q = tl.load(Q + q_off)
            do = tl.load(DO + q_off)
            lse = tl.load(LSE + bh * N + offs_m)
            delta = tl.load(DELTA + bh * N + offs_m)

        qkT = tl.dot(k, tl.trans(q)) * qk_scale
        pT = tl.math.exp2(qkT - lse[None, :])
        if MASKED:
            diff = offs_n[:, None] - offs_m[None, :]
            keep = (diff >= -WL) & (diff <= WR) & row_ok[None, :]
            pT = tl.where(keep, pT, 0.0)
        dv += tl.dot(pT.to(do.dtype), do)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - delta[None, :])
        dk += tl.dot(dsT.to(q.dtype), q)
    return dk, dv


@triton.autotune(configs=_BWD_CONFIGS, key=["N", "WL", "WR", "HEAD_DIM"])
@triton.jit
def _swfa_bwd_dkdv(Q, K, V, DO, DK, DV, LSE, DELTA, sm_scale, stride_qz, stride_kz, stride_h, stride_n,
                   H, GROUP, N, WL, WR,
                   HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # One program per (key block, batch * K/V head); under GQA it accumulates
    # dK/dV over all GROUP query heads that share this K/V head, so no atomics.
    start_n = tl.program_id(0) * BLOCK_N
    bhk = tl.program_id(1)
    HKV = H // GROUP
    off_z = bhk // HKV
    off_hk = bhk % HKV

    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    kv_off = off_z * stride_kz + off_hk * stride_h + offs_n[:, None] * stride_n + offs_d[None, :]
    k = tl.load(K + kv_off, mask=offs_n[:, None] < N, other=0.0)
    v = tl.load(V + kv_off, mask=offs_n[:, None] < N, other=0.0)
    dk = tl.zeros([BLOCK_N, HEAD_DIM], tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], tl.float32)
    qk_scale = sm_scale * 1.44269504

    # Query rows whose window reaches keys [start_n, c1]: [start_n - WR, c1 + WL].
    # A query block [m0, m0 + BLOCK_M) is fully inside (Lemma 1) and in bounds iff
    # m0 >= c1 - WR, m0 + BLOCK_M - 1 <= start_n + WL, and m0 + BLOCK_M <= N.
    c1 = tl.minimum(start_n + BLOCK_N, N) - 1
    lo = (tl.maximum(start_n - WR, 0) // BLOCK_M) * BLOCK_M
    hi = tl.minimum(c1 + WL, N - 1) + 1
    mid_lo = (tl.maximum(c1 - WR, 0) + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    mid_lo = tl.minimum(tl.maximum(mid_lo, lo), hi)
    last = tl.minimum(start_n + WL - BLOCK_M + 1, N - BLOCK_M)  # > -BLOCK_M, so the sum is positive
    mid_hi = (last + BLOCK_M) // BLOCK_M * BLOCK_M
    mid_hi = tl.maximum(mid_hi, mid_lo)

    for g in range(GROUP):
        bh = off_z * H + off_hk * GROUP + g
        q_base = off_z * stride_qz + (off_hk * GROUP + g) * stride_h
        dk, dv = _dkdv_inner(dk, dv, k, v, Q, DO, LSE, DELTA, q_base, bh, lo, mid_lo, offs_n, offs_d,
                             qk_scale, N, WL, WR, stride_n, True, BLOCK_M)
        dk, dv = _dkdv_inner(dk, dv, k, v, Q, DO, LSE, DELTA, q_base, bh, mid_lo, mid_hi, offs_n, offs_d,
                             qk_scale, N, WL, WR, stride_n, False, BLOCK_M)
        dk, dv = _dkdv_inner(dk, dv, k, v, Q, DO, LSE, DELTA, q_base, bh, mid_hi, hi, offs_n, offs_d,
                             qk_scale, N, WL, WR, stride_n, True, BLOCK_M)

    tl.store(DK + kv_off, (dk * sm_scale).to(DK.dtype.element_ty), mask=offs_n[:, None] < N)
    tl.store(DV + kv_off, dv.to(DV.dtype.element_ty), mask=offs_n[:, None] < N)


@triton.jit
def _dq_inner(dq, q, do, lse, delta, K, V, kv_base, start, end, offs_m, offs_d,
              qk_scale, N, WL, WR, stride_n,
              MASKED: tl.constexpr, BLOCK_N: tl.constexpr):
    for start_n in range(start, end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_off = kv_base + offs_n[:, None] * stride_n + offs_d[None, :]
        if MASKED:
            k = tl.load(K + kv_off, mask=offs_n[:, None] < N, other=0.0)
            v = tl.load(V + kv_off, mask=offs_n[:, None] < N, other=0.0)
        else:
            k = tl.load(K + kv_off)
            v = tl.load(V + kv_off)

        qk = tl.dot(q, tl.trans(k)) * qk_scale
        p = tl.math.exp2(qk - lse[:, None])
        if MASKED:
            diff = offs_n[None, :] - offs_m[:, None]
            keep = (diff >= -WL) & (diff <= WR) & (offs_n[None, :] < N)
            p = tl.where(keep, p, 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(k.dtype), k)
    return dq


@triton.autotune(configs=_BWD_CONFIGS, key=["N", "WL", "WR", "HEAD_DIM"])
@triton.jit
def _swfa_bwd_dq(Q, K, V, DO, DQ, LSE, DELTA, sm_scale, stride_qz, stride_kz, stride_h, stride_n,
                 H, GROUP, N, WL, WR,
                 HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    start_m = tl.program_id(0) * BLOCK_M
    bh = tl.program_id(1)
    base = (bh // H) * stride_qz + (bh % H) * stride_h
    kv_base = (bh // H) * stride_kz + ((bh % H) // GROUP) * stride_h

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    row_ok = offs_m < N
    q_off = base + offs_m[:, None] * stride_n + offs_d[None, :]
    q = tl.load(Q + q_off, mask=row_ok[:, None], other=0.0)
    do = tl.load(DO + q_off, mask=row_ok[:, None], other=0.0)
    lse = tl.load(LSE + bh * N + offs_m, mask=row_ok, other=0.0)
    delta = tl.load(DELTA + bh * N + offs_m, mask=row_ok, other=0.0)
    dq = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    qk_scale = sm_scale * 1.44269504

    # Same key range and mask-free interior as the forward pass.
    r1 = tl.minimum(start_m + BLOCK_M, N) - 1
    lo = (tl.maximum(start_m - WL, 0) // BLOCK_N) * BLOCK_N
    hi = tl.minimum(r1 + WR, N - 1) + 1
    mid_lo = (tl.maximum(r1 - WL, 0) + BLOCK_N - 1) // BLOCK_N * BLOCK_N
    mid_lo = tl.minimum(tl.maximum(mid_lo, lo), hi)
    mid_hi = tl.minimum((start_m + WR + 1) // BLOCK_N, N // BLOCK_N) * BLOCK_N
    mid_hi = tl.maximum(mid_hi, mid_lo)

    dq = _dq_inner(dq, q, do, lse, delta, K, V, kv_base, lo, mid_lo, offs_m, offs_d,
                   qk_scale, N, WL, WR, stride_n, True, BLOCK_N)
    dq = _dq_inner(dq, q, do, lse, delta, K, V, kv_base, mid_lo, mid_hi, offs_m, offs_d,
                   qk_scale, N, WL, WR, stride_n, False, BLOCK_N)
    dq = _dq_inner(dq, q, do, lse, delta, K, V, kv_base, mid_hi, hi, offs_m, offs_d,
                   qk_scale, N, WL, WR, stride_n, True, BLOCK_N)

    tl.store(DQ + q_off, (dq * sm_scale).to(DQ.dtype.element_ty), mask=row_ok[:, None])


class _SWFA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, wl, wr):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        B, H, N, D = q.shape
        HKV = k.shape[1]
        assert H % HKV == 0, "query heads must be a multiple of K/V heads"
        o = torch.empty_like(q)
        lse = torch.empty((B * H, N), device=q.device, dtype=torch.float32)
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_M"]), B * H)
        _swfa_fwd[grid](q, k, v, o, lse, D ** -0.5, q.stride(0), k.stride(0), q.stride(1), q.stride(2),
                        H, H // HKV, N, wl, wr, HEAD_DIM=D)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.window = (wl, wr)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        wl, wr = ctx.window
        do = do.contiguous()
        B, H, N, D = q.shape
        HKV = k.shape[1]
        delta = (o.float() * do.float()).sum(-1).reshape(B * H, N)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        strides = (q.stride(0), k.stride(0), q.stride(1), q.stride(2))
        _swfa_bwd_dkdv[lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), B * HKV)](
            q, k, v, do, dk, dv, lse, delta, D ** -0.5, *strides, H, H // HKV, N, wl, wr, HEAD_DIM=D)
        _swfa_bwd_dq[lambda meta: (triton.cdiv(N, meta["BLOCK_M"]), B * H)](
            q, k, v, do, dq, lse, delta, D ** -0.5, *strides, H, H // HKV, N, wl, wr, HEAD_DIM=D)
        return dq, dk, dv, None, None


def swfa_forward(q, k, v, wl, wr):
    """q: (B, H, N, D); k, v: (B, H_kv, N, D) with H a multiple of H_kv (GQA/MQA).
    fp16 or bf16, D in {16, 32, 64, 128}. Query i attends to keys [i - wl, i + wr].
    Differentiable: supports .backward()."""
    return _SWFA.apply(q, k, v, wl, wr)


def _reference(q, k, v, wl, wr):
    n = q.shape[-2]
    group = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
    i = torch.arange(n, device=q.device)[:, None]
    j = torch.arange(n, device=q.device)[None, :]
    s = (q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
    s = s.masked_fill(~((j - i >= -wl) & (j - i <= wr)), float("-inf"))
    return torch.softmax(s, -1) @ v


if __name__ == "__main__":
    # (B, H, H_kv, N, D, wl, wr, dtype): symmetric, asymmetric, causal+window, ragged N,
    # window > N, diagonal only, multi-head, long sequence; then BF16 and GQA cases.
    fp16, bf16 = torch.float16, torch.bfloat16
    configs = [
        (1, 1, 1, 128, 64, 2, 2, fp16), (1, 1, 1, 128, 64, 8, 2, fp16), (1, 1, 1, 256, 64, 6, 0, fp16),
        (1, 1, 1, 45, 64, 4, 4, fp16), (1, 1, 1, 100, 64, 500, 500, fp16), (1, 1, 1, 512, 64, 0, 0, fp16),
        (2, 8, 8, 1024, 64, 64, 64, fp16), (1, 4, 4, 2048, 128, 512, 512, fp16),
        (1, 4, 4, 4096, 128, 512, 0, fp16), (1, 2, 2, 1000, 128, 37, 91, fp16),
        (1, 4, 4, 2048, 128, 512, 512, bf16), (1, 4, 4, 4096, 128, 512, 0, bf16),
        (2, 8, 8, 1000, 64, 37, 91, bf16),
        (1, 8, 2, 2048, 128, 512, 0, fp16), (2, 8, 1, 1000, 64, 64, 64, fp16),
        (1, 32, 8, 4096, 128, 1024, 0, bf16),
    ]
    torch.manual_seed(0)
    failed = 0
    for B, H, HKV, N, D, wl, wr, dt in configs:
        q = torch.randn(B, H, N, D, device="cuda", dtype=dt, requires_grad=True)
        k, v = (torch.randn(B, HKV, N, D, device="cuda", dtype=dt, requires_grad=True) for _ in range(2))
        out = swfa_forward(q, k, v, wl, wr)
        do = torch.randn_like(out)
        out.backward(do)

        # FlashAttention's test criterion: our error vs the FP32 reference must be
        # within 2x the error of plain PyTorch attention run in the same low precision,
        # plus a small atol. (Relative error breaks when the true gradient is ~0.)
        q32, k32, v32 = (t.detach().float().requires_grad_() for t in (q, k, v))
        ref = _reference(q32, k32, v32, wl, wr)
        ref.backward(do.float())
        ql, kl, vl = (t.detach().clone().requires_grad_() for t in (q, k, v))
        ref_low = _reference(ql, kl, vl, wl, wr)
        ref_low.backward(do)

        ok = True
        errs = {}
        for name, ours, low, exact in [("out", out, ref_low, ref), ("dq", q.grad, ql.grad, q32.grad),
                                       ("dk", k.grad, kl.grad, k32.grad), ("dv", v.grad, vl.grad, v32.grad)]:
            e_ours = (ours.float() - exact).abs().max().item()
            e_low = (low.float() - exact).abs().max().item()
            errs[name] = e_ours
            ok &= e_ours <= 2 * e_low + 1e-3
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  B={B} H={H:2d}/{HKV:2d} N={N:5d} D={D:3d} wl={wl:4d} wr={wr:3d} "
              f"{str(dt)[6:]:8s} max abs err: out {errs['out']:.1e}  dq {errs['dq']:.1e}  "
              f"dk {errs['dk']:.1e}  dv {errs['dv']:.1e}")
    print(f"\n{len(configs) - failed}/{len(configs)} passed on {torch.cuda.get_device_name()}")
    raise SystemExit(1 if failed else 0)
