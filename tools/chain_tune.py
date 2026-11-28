"""Tune the dense3 GEMV configs in a layer chain (q_a+kv, q_b, wo_b, shared gate_up, shared down, x 6 layers of weights cycled
through > L2), the way decode runs them, instead of one shape repeated. Coordinate descent per shape: keep the others at their
current config, try candidates, keep the best chain time; two passes. Also reports the serving dispatch (sm120_dense3.gemv) as
the baseline. Run in the serving image: python3 chain_tune.py <out.json> [M list]"""
import importlib.util, itertools, json, os, sys
import torch

OUT = sys.argv[1]
MS = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "8,16,32").split(",")]
os.environ.setdefault("DS41_DENSE_TABLE", "/opt/recipe/kernels/sm120_dense_table_v3.json")
os.environ.setdefault("DS41_DENSE_MBLOCK", "32"); os.environ.setdefault("DS41_DENSE_TWO_M", "1"); os.environ.setdefault("DS41_DENSE_GEMV_MAX", "128")
os.environ.setdefault("DS41_DENSE3_TABLE", "/opt/recipe/kernels/sm120_dense3_table.json")
sp = importlib.util.spec_from_file_location("d3", "/opt/recipe/kernels/sm120_dense3.py")
d3 = importlib.util.module_from_spec(sp); sp.loader.exec_module(d3)
dev = torch.device("cuda")
SHAPES = [(1792, 5120), (16384, 1280), (5120, 4096), (2304, 5120), (5120, 1152)]
COPIES = 3
NSM = torch.cuda.get_device_properties(dev).multi_processor_count


def mk(N, K):
    w = (torch.randint(0, 0x7E, (N, K), dtype=torch.uint8, device=dev) | (torch.randint(0, 2, (N, K), dtype=torch.uint8, device=dev) << 7)).view(torch.float8_e4m3fn)
    return w, torch.randint(118, 128, (N, K // 32), dtype=torch.uint8, device=dev)


sets = [[mk(*sh) for sh in SHAPES] for _ in range(COPIES)]


def chain_fn(xs, cfgs):
    def f():
        for c in range(COPIES * 2):
            for i, (N, K) in enumerate(SHAPES):
                w, s = sets[c % COPIES][i]
                if cfgs is None or cfgs[i] is None:
                    d3.gemv(xs[K], w, s)
                else:
                    d3.gemvx(xs[K], w, s, None, cfgs[i])
    return f


def timed(f):
    f(); torch.cuda.synchronize()
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(st):
        f(); torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=st):
            f()
    torch.cuda.synchronize()
    ts = []
    for _ in range(9):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3 / (COPIES * 2))
    del g
    return sorted(ts)[4]   # us per layer (5 GEMVs)


def cands(M, N, K):
    BM = d3.bm_of(M)
    out = []
    for BN, BK, nw, ns in itertools.product((32, 64, 128), (64, 128, 256), (4, 8), (2, 3)):
        if ns * (BM * BK * 2 + BN * BK) > 96 * 1024:
            continue
        nt = -(-N // BN); kit = -(-K // BK)
        for S in sorted({1, 2, 3, 4, 6, 8, 10, 12, 16}):
            if S > kit or nt * S > 6 * NSM or nt * S < NSM // 3:
                continue
            out.append((BN, BK, S, nw, ns))
    return out


res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for M in MS:
    xs = {K: (torch.randn(M, K, device=dev) * 0.5).bfloat16() for K in {k for _, k in SHAPES}}
    base = timed(chain_fn(xs, None))
    # start from the serving configs where dense3 has one, else the best single candidate found below
    cur = [d3._D3_TABLE.get((N, K, d3.bm_of(M))) for N, K in SHAPES]
    for i, c in enumerate(cur):
        if c is None:
            cur[i] = cands(M, *SHAPES[i])[0]
    best = timed(chain_fn(xs, cur))
    for _pass in range(2):
        for i, (N, K) in enumerate(SHAPES):
            for c in cands(M, N, K):
                trial = list(cur); trial[i] = c
                try:
                    t = timed(chain_fn(xs, trial))
                except Exception:
                    continue
                if t < best * 0.995:
                    best, cur = t, trial
    # correctness of the tuned configs against the serving dispatch
    err = 0.0
    for i, (N, K) in enumerate(SHAPES):
        w, s = sets[0][i]
        a = d3.gemv(xs[K], w, s).float(); b = d3.gemvx(xs[K], w, s, None, cur[i]).float()
        err = max(err, ((a - b).abs().max() / a.abs().max()).item())
    res[str(M)] = {"serving_us_per_layer": base, "tuned_us_per_layer": best, "cfgs": {f"{N},{K}": list(c) for (N, K), c in zip(SHAPES, cur)},
                   "max_rel_diff": err}
    print(f"M {M:3d}: serving dispatch {base:6.1f} us/layer -> chain-tuned {best:6.1f} us/layer ({base / best:4.2f}x), max rel diff {err:.1e}",
          flush=True)
    for (N, K), c in zip(SHAPES, cur):
        print(f"   {N},{K}: {c}", flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
print("CHAIN_DONE")
