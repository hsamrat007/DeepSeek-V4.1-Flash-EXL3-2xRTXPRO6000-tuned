"""sm120 dense FP8 path for DeepSeek-V4.1 on SM120 (replaces Marlin W8A16 for the block-FP8 dense layers).

Weights stay in the checkpoint layout: W [N, K] float8_e4m3fn with power-of-two E8M0 scales per (row, 32 K) [N, K/32]
(the Mxfp8 layout vLLM hands to Marlin). Dequantization w * 2^(s-127) is exact in bf16, so both paths below compute the
same W8A16 product Marlin does (bf16 activations, fp32 accumulation), only the summation order differs.
  decode (M <= GEMV_MAX rows): split-K Triton GEMV, dequant in registers, deterministic partial-sum reduce -> bf16
  prefill: Triton dequant into a bf16 scratch, cuBLAS bf16 GEMM
"""
import os, torch, triton, triton.language as tl

GEMV_MAX = int(os.environ.get("DS41_DENSE_GEMV_MAX", "32"))


@triton.jit
def _gemv2_kernel(x_ptr, w_ptr, s_ptr, o_ptr, M, N, K, KS, sxm, swn, ssn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PARTIAL: tl.constexpr):
    """rows 33..2*BM: each program dequantizes its weight tile once and feeds two BM-row MMAs."""
    pid_n = tl.program_id(0); pid_s = tl.program_id(1)
    rm0 = tl.arange(0, BM); rm1 = BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN); rk = tl.arange(0, BK); rg = tl.arange(0, BK // 32)
    acc0 = tl.zeros((BM, BN), dtype=tl.float32); acc1 = tl.zeros((BM, BN), dtype=tl.float32)
    k0 = pid_s * KS
    for kk in range(0, KS, BK):
        kb = k0 + kk
        k = kb + rk
        wq = tl.load(w_ptr + rn[:, None] * swn + k[None, :], mask=(rn[:, None] < N) & (k[None, :] < K), other=0.0)
        sc = tl.load(s_ptr + rn[:, None] * ssn + (kb // 32 + rg)[None, :], mask=(rn[:, None] < N) & ((kb + rg * 32)[None, :] < K), other=127)
        f = tl.exp2(sc.to(tl.float32) - 127.0)
        wt = tl.trans(tl.reshape(tl.reshape(wq.to(tl.float32), (BN, BK // 32, 32)) * f[:, :, None], (BN, BK)).to(tl.bfloat16))
        x0 = tl.load(x_ptr + rm0[:, None] * sxm + k[None, :], mask=(rm0[:, None] < M) & (k[None, :] < K), other=0.0)
        x1 = tl.load(x_ptr + rm1[:, None] * sxm + k[None, :], mask=(rm1[:, None] < M) & (k[None, :] < K), other=0.0)
        acc0 += tl.dot(x0, wt); acc1 += tl.dot(x1, wt)
    if PARTIAL:
        base = o_ptr + pid_s * M * N
        tl.store(base + rm0[:, None] * N + rn[None, :], acc0, mask=(rm0[:, None] < M) & (rn[None, :] < N))
        tl.store(base + rm1[:, None] * N + rn[None, :], acc1, mask=(rm1[:, None] < M) & (rn[None, :] < N))
    else:
        tl.store(o_ptr + rm0[:, None] * N + rn[None, :], acc0.to(tl.bfloat16), mask=(rm0[:, None] < M) & (rn[None, :] < N))
        tl.store(o_ptr + rm1[:, None] * N + rn[None, :], acc1.to(tl.bfloat16), mask=(rm1[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _gemv_kernel(x_ptr, w_ptr, s_ptr, o_ptr, M, N, K, KS, sxm, swn, ssn,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PARTIAL: tl.constexpr):
    pid_n = tl.program_id(0); pid_s = tl.program_id(1); pid_m = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN); rk = tl.arange(0, BK); rg = tl.arange(0, BK // 32)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k0 = pid_s * KS
    for kk in range(0, KS, BK):
        kb = k0 + kk
        k = kb + rk
        xa = tl.load(x_ptr + rm[:, None] * sxm + k[None, :], mask=(rm[:, None] < M) & (k[None, :] < K), other=0.0)
        wq = tl.load(w_ptr + rn[:, None] * swn + k[None, :], mask=(rn[:, None] < N) & (k[None, :] < K), other=0.0)
        sc = tl.load(s_ptr + rn[:, None] * ssn + (kb // 32 + rg)[None, :],
                     mask=(rn[:, None] < N) & ((kb + rg * 32)[None, :] < K), other=127)
        f = tl.exp2(sc.to(tl.float32) - 127.0)                                   # [BN, BK/32]
        wf = tl.reshape(tl.reshape(wq.to(tl.float32), (BN, BK // 32, 32)) * f[:, :, None], (BN, BK))
        acc += tl.dot(xa, tl.trans(wf.to(tl.bfloat16)))
    if PARTIAL:
        tl.store(o_ptr + pid_s * M * N + rm[:, None] * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))
    else:
        tl.store(o_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _reduce_kernel(p_ptr, b_ptr, o_ptr, S, MN, N, HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(0, S):
        acc += tl.load(p_ptr + s * MN + i, mask=m, other=0.0)
    if HAS_BIAS:
        acc += tl.load(b_ptr + i % N, mask=m, other=0.0).to(tl.float32)
    tl.store(o_ptr + i, acc.to(tl.bfloat16), mask=m)


@triton.jit
def _dequant_kernel(w_ptr, s_ptr, o_ptr, N, K, swn, ssn, BN: tl.constexpr, BK: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN); kb = tl.program_id(1) * BK
    rk = kb + tl.arange(0, BK); rg = tl.arange(0, BK // 32)
    msk = (rn[:, None] < N) & (rk[None, :] < K)
    wq = tl.load(w_ptr + rn[:, None] * swn + rk[None, :], mask=msk, other=0.0)
    sc = tl.load(s_ptr + rn[:, None] * ssn + (kb // 32 + rg)[None, :], mask=(rn[:, None] < N) & ((kb + rg * 32)[None, :] < K), other=127)
    f = tl.exp2(sc.to(tl.float32) - 127.0)
    wf = tl.reshape(tl.reshape(wq.to(tl.float32), (BN, BK // 32, 32)) * f[:, :, None], (BN, BK))
    tl.store(o_ptr + rn[:, None] * K + rk[None, :], wf.to(tl.bfloat16), mask=msk)


_NSM = {}
def _nsm(dev):
    v = _NSM.get(dev.index)
    if v is None:
        v = _NSM[dev.index] = torch.cuda.get_device_properties(dev).multi_processor_count
    return v


_TABLE = None
def _table():
    global _TABLE
    if _TABLE is None:
        import json
        try:
            _TABLE = {tuple(int(v) for v in k.split(",")): tuple(c) for k, c in
                      json.load(open(os.environ.get("DS41_DENSE_TABLE", "/opt/recipe/kernels/sm120_dense_table.json"))).items()}
        except Exception:
            _TABLE = {}
    return _TABLE


def _cfg(M, N, K, nsm):
    """(BN, BK, S, warps, stages): enough programs in flight to stream the weight at full bandwidth."""
    BMb = 16 if M <= 16 else 32 if M <= 32 else 64
    t = _table().get((N, K, BMb))                             # tuned by dense_bench.py --sweep --emit
    if t is not None and not os.environ.get("DS41_DENSE_CFG"):
        return t
    BK = 256 if K >= 2048 else 128
    BN = 64 if N >= 8192 else 32
    nb = triton.cdiv(N, BN); kit = triton.cdiv(K, BK)
    S = max(1, min(kit // 2, (3 * nsm + nb - 1) // nb))      # >= 2 K-iterations per program, ~3 programs per SM
    env = os.environ.get("DS41_DENSE_CFG")                   # tuning override "BN,BK,S,warps,stages"
    if env:
        BN, BK, S, w, st = (int(v) for v in env.split(",")); return BN, BK, max(1, S), w, st
    return BN, BK, S, 4, 3


MBLOCK = int(os.environ.get("DS41_DENSE_MBLOCK", "32"))
SPLIT_ROWS = int(os.environ.get("DS41_DENSE_SPLIT_ROWS", "0") or 0)   # calls above this many rows run as row chunks
TWO_M = os.environ.get("DS41_DENSE_TWO_M", "0") == "1"   # measured no gain at 48 rows (2026-09-29)   # rows > MBLOCK: 32-row blocks as grid z (weight tile re-read from L2)


def gemv(x2, w, s, bias=None):
    M, K = x2.shape; N = w.shape[0]
    if SPLIT_ROWS and M > SPLIT_ROWS:   # 2026-11-28: >64-row decode calls as 64-row GEMVs (one tuned path, no smem blow-up)
        return torch.cat([gemv(x2[r:r + SPLIT_ROWS], w, s, bias) for r in range(0, M, SPLIT_ROWS)])
    BM = 16 if M <= 16 else 32 if M <= 32 else (MBLOCK if MBLOCK in (16, 32) else 64)
    nmb = triton.cdiv(M, BM)
    BN, BK, S, nw, ns = _cfg(min(M, BM), N, K, _nsm(x2.device))
    if nmb > 2 or (nmb == 2 and not TWO_M):   # z blocks re-read the weight tile (L2)
        S = max(1, S // nmb) if S > 1 else 1
    kit = triton.cdiv(K, BK); S = min(S, kit); KS = triton.cdiv(kit, S) * BK; S = triton.cdiv(K, KS)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
    if nmb == 2 and TWO_M:   # 33..64 rows: one dequant per weight tile, two MMAs
        kern = _gemv2_kernel; grid_z = 1
    else:
        kern = _gemv_kernel; grid_z = nmb
    if S == 1 and bias is None:
        kern[(triton.cdiv(N, BN), 1, grid_z)](x2, w, s, out, M, N, K, KS, x2.stride(0), w.stride(0), s.stride(0),
                                             BM=BM, BN=BN, BK=BK, PARTIAL=False, num_warps=nw, num_stages=ns)
        return out
    part = torch.empty((S, M, N), dtype=torch.float32, device=x2.device)
    kern[(triton.cdiv(N, BN), S, grid_z)](x2, w, s, part, M, N, K, KS, x2.stride(0), w.stride(0), s.stride(0),
                                         BM=BM, BN=BN, BK=BK, PARTIAL=True, num_warps=nw, num_stages=ns)
    MN = M * N
    _reduce_kernel[(triton.cdiv(MN, 1024),)](part, bias if bias is not None else part, out, S, MN, N,
                                             HAS_BIAS=bias is not None, BLOCK=1024)
    return out


def dequant(w, s):
    N, K = w.shape
    out = torch.empty((N, K), dtype=torch.bfloat16, device=w.device)
    _dequant_kernel[(triton.cdiv(N, 64), triton.cdiv(K, 128))](w, s, out, N, K, w.stride(0), s.stride(0), BN=64, BK=128)
    return out


def quantize(wb):
    """bf16/fp32 [N, K] -> (fp8 e4m3 [N, K], e8m0 uint8 [N, K/32]): power-of-two scale per (row, 32 K), MXFP8 style."""
    N, K = wb.shape; out_q = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=wb.device)
    out_s = torch.empty((N, K // 32), dtype=torch.uint8, device=wb.device)
    for r in range(0, N, 8192):   # chunked to bound the fp32 temporary
        blk = wb[r:r + 8192].float().view(-1, K // 32, 32)
        e = torch.ceil(torch.log2(blk.abs().amax(-1).clamp_min(1e-30) / 448.0)).clamp(-127, 127)
        out_q[r:r + 8192] = (blk * torch.exp2(-e)[:, :, None]).view(-1, K).to(torch.float8_e4m3fn)
        out_s[r:r + 8192] = (e + 127).to(torch.uint8)
    return out_q, out_s


def linear(x, w, s, bias=None, gemv_max=None, chunk_max=0):
    """y = x @ dequant(w, s)^T (+ bias), x bf16 [..., K] -> bf16 [..., N]."""
    xs = x.shape; K = xs[-1]; x2 = x.reshape(-1, K)
    if x2.dtype != torch.bfloat16:
        x2 = x2.to(torch.bfloat16)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = x2.shape[0]; gm = GEMV_MAX if gemv_max is None else gemv_max
    if 0 < M <= gm:
        y = gemv(x2, w, s, bias)
    elif M <= chunk_max:   # e.g. the FP8 lm_head at 8 streams x 6 tokens: row chunks through the GEMV, never a full dequant
        y = torch.cat([gemv(x2[r:r + gm], w, s, bias) for r in range(0, M, gm)])
    else:
        y = torch.mm(x2, dequant(w, s).t())
        if bias is not None:
            y = y + bias
    return y.view(*xs[:-1], w.shape[0])
