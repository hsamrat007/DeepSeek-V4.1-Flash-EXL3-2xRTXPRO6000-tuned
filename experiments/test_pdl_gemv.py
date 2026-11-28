"""Programmatic dependent launch (PDL) for the decode dense GEMV: a per-layer chain of the five dense GEMV shapes at small M,
replayed in a CUDA graph, with the dense3 one-pass kernel launched normally vs with launch_pdl=True + griddepcontrol.wait at the
top (and launch_dependents after the main loop), so each GEMV's CTAs are dispatched while the previous kernel drains.
Weights rotate through > L2. Run in the serving image: python3 test_pdl_gemv.py [M list]"""
import os, sys
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_wait, gdc_launch_dependents

MS = [int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "8,16").split(",")]


@triton.jit
def _gemvp_kernel(x_ptr, w_ptr, s_ptr, o_ptr, p_ptr, c_ptr, M, N, K, KS, S, sxm, swn, ssn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr, PDL: tl.constexpr, TRIG: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    rg = tl.arange(0, BK // 32)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k0 = pid_s * KS
    if PDL:
        gdc_wait()
    for kk in range(0, KS, BK):
        kb = k0 + kk
        k = kb + rk
        wq = tl.load(w_ptr + rn[:, None] * swn + k[None, :], mask=(rn[:, None] < N) & (k[None, :] < K), other=0.0)
        sc = tl.load(s_ptr + rn[:, None] * ssn + (kb // 32 + rg)[None, :], mask=(rn[:, None] < N) & ((kb + rg * 32)[None, :] < K), other=127)
        f = tl.exp2(sc.to(tl.float32) - 127.0)
        wt = tl.trans(tl.reshape(tl.reshape(wq.to(tl.float32), (BN, BK // 32, 32)) * f[:, :, None], (BN, BK)).to(tl.bfloat16))
        xa = tl.load(x_ptr + rm[:, None] * sxm + k[None, :], mask=(rm[:, None] < M) & (k[None, :] < K), other=0.0)
        acc += tl.dot(xa, wt)
    if TRIG:
        gdc_launch_dependents()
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
            tl.store(o_ptr + off, tot.to(tl.bfloat16), mask=om)
            tl.atomic_xchg(c_ptr + pid_n, 0, sem="relaxed", scope="gpu")
    else:
        tl.store(o_ptr + off, acc.to(tl.bfloat16), mask=om)


dev = torch.device("cuda")
CNT = torch.zeros(8192, dtype=torch.int32, device=dev)
# per-layer dense decode GEMVs (N, K) with the dense3 table configs at BM 16 (BN, BK, S, warps, stages)
LAYER = [((1792, 5120), (32, 64, 10, 4, 3)), ((16384, 1280), (32, 128, 1, 4, 3)), ((5120, 4096), (32, 128, 4, 4, 2)),
         ((2304, 5120), (32, 256, 6, 4, 2)), ((5120, 1152), (64, 64, 6, 8, 2))]


def gemv(x, w, s, cfg, pdl, trig):
    M, K = x.shape; N = w.shape[0]
    BN, BK, S, nw, ns = cfg
    BM = 16 if M <= 16 else 32 if M <= 32 else 64
    kit = triton.cdiv(K, BK); S = max(1, min(S, kit)); KS = triton.cdiv(kit, S) * BK; S = triton.cdiv(K, KS)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    part = torch.empty((S, M, N), dtype=torch.float32, device=dev) if S > 1 else out
    kw = dict(launch_pdl=True) if pdl else {}
    _gemvp_kernel[(triton.cdiv(N, BN), S)](x, w, s, out, part, CNT, M, N, K, KS, S, x.stride(0), w.stride(0), s.stride(0),
                                           BM=BM, BN=BN, BK=BK, SPLIT=S > 1, PDL=pdl, TRIG=trig, num_warps=nw, num_stages=ns, **kw)
    return out


def mk(N, K):
    w = (torch.randint(0, 0x7E, (N, K), dtype=torch.uint8, device=dev) | (torch.randint(0, 2, (N, K), dtype=torch.uint8, device=dev) << 7)).view(torch.float8_e4m3fn)
    return w, torch.randint(118, 128, (N, K // 32), dtype=torch.uint8, device=dev)


COPIES = 3   # 3 x ~66 MB per layer set > L2 when cycled
sets = [[mk(*sh) for sh, _ in LAYER] for _ in range(COPIES)]


def chain(xs, pdl, trig):
    outs = []
    for c in range(COPIES * 2):
        for (sh, cfg), (w, s) in zip(LAYER, sets[c % COPIES]):
            outs.append(gemv(xs[sh[1]], w, s, cfg, pdl, trig))
    return outs


def timed(xs, pdl, trig):
    chain(xs, pdl, trig); torch.cuda.synchronize()
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(st):
        chain(xs, pdl, trig); torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=st):
            outs = chain(xs, pdl, trig)
    torch.cuda.synchronize()
    ts = []
    for _ in range(9):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3 / (COPIES * 2 * len(LAYER)))
    return sorted(ts)[4], [o.clone() for o in outs]


for M in MS:
    xs = {K: (torch.randn(M, K, device=dev) * 0.5).bfloat16() for K in (5120, 1280, 4096, 1152)}
    t0, o0 = timed(xs, False, False)
    t1, o1 = timed(xs, True, False)
    t2, o2 = timed(xs, True, True)
    same1 = all(torch.equal(a, b) for a, b in zip(o0, o1)); same2 = all(torch.equal(a, b) for a, b in zip(o0, o2))
    print(f"M {M:3d}: per GEMV  no PDL {t0:6.2f} us | PDL wait {t1:6.2f} us ({t0 / t1:4.2f}x, same {same1}) | "
          f"PDL wait+trigger {t2:6.2f} us ({t0 / t2:4.2f}x, same {same2})", flush=True)
print("PDL_DONE")
