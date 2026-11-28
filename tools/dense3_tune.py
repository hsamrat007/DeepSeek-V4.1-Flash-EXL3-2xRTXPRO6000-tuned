"""Tune / compare the one-pass fused-reduce dense GEMV (sm120_dense3_kern.py) against the serving path (sm120_dense2.gemv with the
serving env) on the dense decode shapes, at the decode row counts. Weights rotate through > 256 MB of copies (every call reads
DRAM) and each timing replays a CUDA graph of REPS calls, like the decode graphs. Run in the serving image on one GPU:
  python3 dense3_tune.py <out.json> [M list, default 6,16,32,64,128] [shape filter N,K;N,K]"""
import importlib.util, itertools, json, os, sys, time
import torch

OUT = sys.argv[1]
MS = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "6,16,32,64,128").split(",")]
os.environ.setdefault("DS41_DENSE_TABLE", "/opt/recipe/kernels/sm120_dense_table_v3.json")
os.environ.setdefault("DS41_DENSE_MBLOCK", "32"); os.environ.setdefault("DS41_DENSE_TWO_M", "1")
os.environ.setdefault("DS41_DENSE_GEMV_MAX", "128")


def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


d2 = load("sm120_dense2_t", "/opt/recipe/kernels/sm120_dense2.py")
d3 = load("sm120_dense3_kern", os.path.join(os.path.dirname(os.path.abspath(__file__)), "sm120_dense3_kern.py"))
dev = torch.device("cuda")
torch.manual_seed(0)
NSM = torch.cuda.get_device_properties(dev).multi_processor_count
SHAPES = [(1792, 5120), (2304, 5120), (4096, 1280), (5120, 1152), (5120, 4096), (16384, 1280), (12800, 6144), (5120, 15360)]
if len(sys.argv) > 3:
    SHAPES = [tuple(int(v) for v in p.split(",")) for p in sys.argv[3].split(";")]
BW = 1.79e12
REPS = 12


def weights(N, K):
    # ~192 MB in rotation (> the 128 MB L2; the server leaves ~1.5 GB free); fp8 bytes drawn directly (no NaN codes 0x7f / 0xff)
    n = max(2, (320 << 20) // (N * K) + 1)   # cyclic over 2.5x L2: every call reads DRAM
    ws = [(torch.randint(0, 0x7E, (N, K), dtype=torch.uint8, device=dev) | (torch.randint(0, 2, (N, K), dtype=torch.uint8, device=dev) << 7)).view(torch.float8_e4m3fn)
          for _ in range(n)]
    ss = [torch.randint(118, 128, (N, K // 32), dtype=torch.uint8, device=dev) for _ in range(n)]
    return ws, ss


def bench(fns):
    for f in fns[:3]:
        f()
    torch.cuda.synchronize()
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(st):
        for f in fns[:REPS]:
            f()
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=st):
            for f in fns[:REPS]:
                f()
    torch.cuda.synchronize()
    ts = []
    for _ in range(7):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3 / REPS)
    del g
    ts.sort()
    return ts[len(ts) // 2]


def ref(x, w, s):   # fp32 reference on the CPU (the GPU has ~1 GB to spare next to the server)
    x, w, s = x.cpu(), w.cpu(), s.cpu()
    f = torch.exp2(s.float() - 127.0).repeat_interleave(32, dim=1)
    return (x.float() @ (w.float() * f).t()).to(dev)


res = {}
for (N, K) in SHAPES:
    ws, ss = weights(N, K)
    nb = N * K * (1 + 1 / 32)
    for M in MS:
        xs = [(torch.randn(M, K, device=dev) * 0.5).to(torch.bfloat16) for _ in range(len(ws))]
        cur = bench([lambda i=i: d2.gemv(xs[i], ws[i], ss[i]) for i in range(len(ws))] * (REPS // len(ws) + 1))
        BM = d3.bm_of(M)
        cands = []
        for BN, BK, nw, ns in itertools.product((32, 64, 128), (64, 128, 256), (4, 8), (2, 3, 4)):
            if ns * (BM * BK * 2 + BN * BK) > 96 * 1024 or BM * BN > 128 * 64 * (nw // 4) * 2:
                continue
            nt = -(-N // BN); kit = -(-K // BK)
            S0 = max(1, min(kit, round(3 * NSM / nt)))
            cands.append((BN, BK, S0, nw, ns))

        def run(cfg):
            nt = -(-N // cfg[0])
            if cfg[2] * M * N * 4 > (96 << 20):
                return None
            try:
                return bench([lambda i=i: d3.gemvx(xs[i], ws[i], ss[i], None, cfg) for i in range(len(ws))] * (REPS // len(ws) + 1))
            except Exception as exc:   # out of resources etc.
                return None

        t0 = time.time()
        stage1 = [(run(c), c) for c in cands]
        stage1 = sorted([r for r in stage1 if r[0] is not None])[:5]
        stage2 = []
        for _, c in stage1:
            nt = -(-N // c[0]); kit = -(-K // c[1])
            for S in sorted({1, 2, 3, 4, 6, 8, 12, 16, 24, 32}):
                if S > kit or nt * S > 8 * NSM:
                    continue
                c2 = (c[0], c[1], S, c[3], c[4])
                t = run(c2)
                if t is not None:
                    stage2.append((t, c2))
        best_t, best = min(stage2 + stage1)
        # correctness of the best config vs fp32 reference and vs the serving path
        x = xs[0]
        y3 = d3.gemvx(x, ws[0], ss[0], None, best).float(); y2 = d2.gemv(x, ws[0], ss[0]).float(); yr = ref(x, ws[0], ss[0])
        sc = yr.abs().max().item()
        e3 = (y3 - yr).abs().max().item() / sc; e2 = (y2 - yr).abs().max().item() / sc
        key = f"{N},{K},{M}"
        res[key] = {"cur_us": cur, "new_us": best_t, "cfg": best, "cur_bw": nb / cur / 1e-6 / BW, "new_bw": nb / best_t / 1e-6 / BW,
                    "err_new": e3, "err_cur": e2}
        print(f"N {N:5d} K {K:5d} M {M:3d} | current {cur:7.1f} us ({100 * nb / cur / 1e-6 / BW:4.0f}% BW) | new {best_t:7.1f} us "
              f"({100 * nb / best_t / 1e-6 / BW:4.0f}%) x{cur / best_t:4.2f} cfg {best} | max err new {e3:.1e} cur {e2:.1e} | {time.time() - t0:.0f}s",
              flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    del ws, ss
    torch.cuda.empty_cache()
print("TUNE_DONE")
