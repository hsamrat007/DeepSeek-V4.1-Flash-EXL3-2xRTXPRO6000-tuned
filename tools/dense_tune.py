"""Decode GEMV micro-benchmark / tuner for the recipe's kernels/sm120_dense.py on the serving shapes (run inside the image, one GPU).
Weights rotate through enough copies to defeat L2 (as in a real decode step), and each measurement replays a CUDA graph of
REPS GEMV calls, like the server's decode graphs.
Usage: python3 dense_tune.py [mode]   mode = compare (default) | sweep
  compare: per shape and M, the current path (MBLOCK=64, table v3) vs MBLOCK=32 grid-z vs MBLOCK=32 TWO_M, in us and % of DRAM BW
  sweep:   for M in (48, 64): best (BN, BK, S, warps, stages) per shape for MBLOCK=64 and for MBLOCK=32+TWO_M; prints table entries"""
import importlib.util, itertools, json, os, sys
import torch

MODE = sys.argv[1] if len(sys.argv) > 1 else "compare"
os.environ.setdefault("DS41_DENSE_TABLE", "/opt/recipe/kernels/sm120_dense_table_v3.json")
spec = importlib.util.spec_from_file_location("sm120_dense_t", "/opt/recipe/kernels/sm120_dense.py")
td = importlib.util.module_from_spec(spec); spec.loader.exec_module(td)
dev = torch.device("cuda")
torch.manual_seed(0)
SHAPES = [(1792, 5120), (2304, 5120), (4096, 1280), (5120, 1152), (5120, 4096), (16384, 1280), (12800, 6144), (5120, 15360)]
BW = 1.79e12   # RTX PRO 6000 DRAM bytes/s (spec)
REPS = 12


def weights(N, K):
    n = max(2, (320 << 20) // (N * K) + 1)   # > 320 MB in rotation: every call reads its weight from DRAM
    ws = [(torch.randn(N, K, device=dev) * 0.05).to(torch.float8_e4m3fn) for _ in range(n)]
    ss = [torch.randint(118, 128, (N, K // 32), dtype=torch.uint8, device=dev) for _ in range(n)]
    return ws, ss


def bench(fn_list):
    """median us per call over graph replays of REPS calls (calls cycle through the weight copies)."""
    for f in fn_list[:3]:
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in fn_list[:REPS]:
            f()
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            for i in range(REPS):
                fn_list[i % len(fn_list)]()
    torch.cuda.synchronize()
    ts = []
    for _ in range(15):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / REPS)
    ts.sort()
    return ts[len(ts) // 2]


def run(N, K, M, ws, ss, x, mblock, two_m, cfg=None):
    td.MBLOCK = mblock; td.TWO_M = two_m
    if cfg:
        os.environ["DS41_DENSE_CFG"] = ",".join(str(v) for v in cfg)
    else:
        os.environ.pop("DS41_DENSE_CFG", None)
    fns = [(lambda w=w, s_=s_: td.gemv(x, w, s_)) for w, s_ in zip(ws, ss)]
    try:
        return bench(fns)
    except Exception as ex:
        return float("inf")
    finally:
        os.environ.pop("DS41_DENSE_CFG", None)


def check(N, K, M, ws, ss, x):
    """all variants must match the dequant + matmul reference (same W8A16 product)."""
    ref = (x.float() @ td.dequant(ws[0], ss[0]).float().t())
    errs = []
    for mb, tm in ((64, False), (32, False), (32, True)):
        td.MBLOCK = mb; td.TWO_M = tm
        y = td.gemv(x, ws[0], ss[0]).float()
        errs.append(float(((y - ref).abs().max() / ref.abs().max().clamp_min(1e-6))))
    return max(errs)


if MODE == "validate":
    pass
elif MODE == "compare":
    print(f"{'N':>6} {'K':>6} {'M':>3} {'ideal':>7} {'mb64':>8} {'mb32z':>8} {'mb32two':>8}   (us per call; % of DRAM BW for the best)")
    for N, K in SHAPES:
        ws, ss = weights(N, K)
        ideal = (N * K + N * K // 32) / BW * 1e6
        for M in (6, 16, 32, 48, 64):
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
            r = [run(N, K, M, ws, ss, x, 64, False), run(N, K, M, ws, ss, x, 32, False), run(N, K, M, ws, ss, x, 32, True)]
            err = check(N, K, M, ws, ss, x) if M in (48, 64) else 0.0
            print(f"{N:>6} {K:>6} {M:>3} {ideal:>7.1f} {r[0]:>8.1f} {r[1]:>8.1f} {r[2]:>8.1f}   best {ideal / min(r) * 100:>4.0f}%"
                  f"{'' if err < 2e-2 else f'  REL ERR {err:.3g}'}", flush=True)
        del ws, ss; torch.cuda.empty_cache()
else:
    out = {}
    grid = list(itertools.product((32, 64, 128), (128, 256), (1, 2, 4, 8), (4, 8), (2, 3)))
    for N, K in SHAPES:
        ws, ss = weights(N, K)
        ideal = (N * K + N * K // 32) / BW * 1e6
        for M in (48, 64):
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
            base = run(N, K, M, ws, ss, x, 64, False)
            best = {}
            for mb, tm in ((64, False), (32, True)):
                bm = 64 if mb == 64 else 32
                res = []
                for cfg in grid:
                    BN, BK, S, w, st = cfg
                    if K % BK or BN * BK > 128 * 256:
                        continue
                    res.append((run(N, K, M, ws, ss, x, mb, tm, cfg), cfg))
                res.sort()
                best[(mb, tm)] = res[0]
            b64, b32 = best[(64, False)], best[(32, True)]
            print(f"{N:>6} {K:>6} M={M:>2}: current {base:7.1f} us | mb64 best {b64[0]:7.1f} {b64[1]} | mb32two best {b32[0]:7.1f} {b32[1]}"
                  f" | ideal {ideal:6.1f}", flush=True)
            out[f"{N},{K},{M}"] = {"current": base, "mb64": [b64[0], list(b64[1])], "mb32two": [b32[0], list(b32[1])], "ideal": ideal}
        del ws, ss; torch.cuda.empty_cache()
    json.dump(out, open("/tmp/dense_sweep.json", "w"), indent=1)
    print("written /tmp/dense_sweep.json")

if MODE == "validate":
    # python3 dense_tune.py validate <patched sm120_dense.py>: env as the 32-seq config (MBLOCK 32, TWO_M, MBLOCK_BIG 64);
    # every serving shape (dense layers + the FP8 lm_head) at 65..160 rows must compile, fit smem, and match the reference.
    spec2 = importlib.util.spec_from_file_location("sm120_dense_v", sys.argv[2])
    tv = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(tv)
    tv.MBLOCK, tv.TWO_M, tv.SPLIT_ROWS = 32, True, 64
    bad = 0
    for N, K in SHAPES + [(64640, 5120)]:
        w = (torch.randn(N, K, device=dev) * 0.05).to(torch.float8_e4m3fn)
        s = torch.randint(118, 128, (N, K // 32), dtype=torch.uint8, device=dev)
        wd = tv.dequant(w, s).float()
        line = []
        for M in (48, 64, 65, 80, 96, 112, 128, 160):
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
            try:
                y = tv.linear(x, w, s, gemv_max=128, chunk_max=256).float()
                ref = x.float() @ wd.t()
                err = float((y - ref).abs().max() / ref.abs().max().clamp_min(1e-6))
                t = bench([lambda: tv.linear(x, w, s, gemv_max=128, chunk_max=256)] * 2)
                ok = err < 2e-2
                bad += not ok
                line.append(f"M{M}:{t:.0f}us{'' if ok else ' ERR%.2g' % err}")
            except Exception as ex:
                bad += 1
                line.append(f"M{M}:FAIL {type(ex).__name__}: {str(ex)[:60]}")
        print(f"{N:>6}x{K:<6} " + "  ".join(line), flush=True)
        del w, s, wd; torch.cuda.empty_cache()
    print("VALIDATE", "OK" if bad == 0 else f"{bad} problems")
