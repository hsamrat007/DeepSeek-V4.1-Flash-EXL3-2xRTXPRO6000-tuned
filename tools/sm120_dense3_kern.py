"""decode GEMV for the block-FP8 dense layers, all rows in one program (BM = 16/32/64/128, so each weight tile
is dequantized and streamed once per call however many rows), split-K with the reduction fused into the kernel: every program
stores its fp32 partial, takes a ticket on a per-N-tile counter, and the last program of the tile sums the S partials in split
order (deterministic, same order as the separate reduce kernel), adds the bias, writes bf16 and re-arms the counter.
Same math as sm120_dense2 (W8A16: exact power-of-two dequant to bf16, bf16 x, fp32 accumulation)."""
import os
import torch
import triton
import triton.language as tl


@triton.jit
def _gemvx_kernel(x_ptr, w_ptr, s_ptr, o_ptr, p_ptr, c_ptr, b_ptr, M, N, K, KS, S, sxm, swn, ssn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr, HAS_BIAS: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    rg = tl.arange(0, BK // 32)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k0 = pid_s * KS
    for kk in range(0, KS, BK):
        kb = k0 + kk
        k = kb + rk
        wq = tl.load(w_ptr + rn[:, None] * swn + k[None, :], mask=(rn[:, None] < N) & (k[None, :] < K), other=0.0)
        sc = tl.load(s_ptr + rn[:, None] * ssn + (kb // 32 + rg)[None, :],
                     mask=(rn[:, None] < N) & ((kb + rg * 32)[None, :] < K), other=127)
        f = tl.exp2(sc.to(tl.float32) - 127.0)
        wt = tl.trans(tl.reshape(tl.reshape(wq.to(tl.float32), (BN, BK // 32, 32)) * f[:, :, None], (BN, BK)).to(tl.bfloat16))
        xa = tl.load(x_ptr + rm[:, None] * sxm + k[None, :], mask=(rm[:, None] < M) & (k[None, :] < K), other=0.0)
        acc += tl.dot(xa, wt)
    om = (rm[:, None] < M) & (rn[None, :] < N)
    off = rm[:, None] * N + rn[None, :]
    if SPLIT:
        MN = M * N
        tl.store(p_ptr + pid_s * MN + off, acc, mask=om)
        tl.debug_barrier()
        old = tl.atomic_add(c_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
        if old == S - 1:
            tot = tl.zeros((BM, BN), dtype=tl.float32)
            for s in range(0, S):
                tot += tl.load(p_ptr + s * MN + off, mask=om, other=0.0, cache_modifier=".cg")
            if HAS_BIAS:
                tot += tl.load(b_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
            tl.store(o_ptr + off, tot.to(tl.bfloat16), mask=om)
            tl.atomic_xchg(c_ptr + pid_n, 0, sem="relaxed", scope="gpu")
    else:
        if HAS_BIAS:
            acc += tl.load(b_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
        tl.store(o_ptr + off, acc.to(tl.bfloat16), mask=om)


_CNT: dict = {}


def _counters(dev, n):
    """per (device, stream) ticket counters, zero between calls (each call's last programs re-arm them)."""
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    c = _CNT.get(key)
    if c is None or c.numel() < n:
        c = torch.zeros(max(n, 4096), dtype=torch.int32, device=dev)
        _CNT[key] = c
    return c


def bm_of(M):
    return 16 if M <= 16 else 32 if M <= 32 else 64 if M <= 64 else 128


def gemvx(x2, w, s, bias, cfg):
    """cfg = (BN, BK, S, warps, stages); x2 [M, K] bf16 contiguous, M <= 128."""
    M, K = x2.shape
    N = w.shape[0]
    BN, BK, S, nw, ns = cfg
    BM = bm_of(M)
    kit = triton.cdiv(K, BK)
    S = max(1, min(S, kit))
    KS = triton.cdiv(kit, S) * BK
    S = triton.cdiv(K, KS)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
    nt = triton.cdiv(N, BN)
    if S == 1:
        _gemvx_kernel[(nt, 1)](x2, w, s, out, out, out, bias if bias is not None else out, M, N, K, KS, 1,
                               x2.stride(0), w.stride(0), s.stride(0), BM=BM, BN=BN, BK=BK, SPLIT=False,
                               HAS_BIAS=bias is not None, num_warps=nw, num_stages=ns)
        return out
    part = torch.empty((S, M, N), dtype=torch.float32, device=x2.device)
    cnt = _counters(x2.device, nt)
    _gemvx_kernel[(nt, S)](x2, w, s, out, part, cnt, bias if bias is not None else out, M, N, K, KS, S,
                           x2.stride(0), w.stride(0), s.stride(0), BM=BM, BN=BN, BK=BK, SPLIT=True,
                           HAS_BIAS=bias is not None, num_warps=nw, num_stages=ns)
    return out
