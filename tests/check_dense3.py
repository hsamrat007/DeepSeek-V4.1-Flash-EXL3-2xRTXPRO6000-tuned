"""sm120_dense3 (table dispatch) vs sm120_dense2 on every dense decode shape and many row counts: output agreement and time
(CUDA graph replays, weights from DRAM). Run in the serving image on a free GPU:
  python3 check_dense3.py /path/sm120_dense3.py /path/sm120_dense3_table.json"""
import importlib.util, os, sys
import torch

os.environ.setdefault("DS41_DENSE_TABLE", "/opt/recipe/kernels/sm120_dense_table_v3.json")
os.environ.setdefault("DS41_DENSE_MBLOCK", "32"); os.environ.setdefault("DS41_DENSE_TWO_M", "1")
os.environ.setdefault("DS41_DENSE_GEMV_MAX", "128")
os.environ["DS41_DENSE3_TABLE"] = sys.argv[2]


def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


d2 = load("d2", "/opt/recipe/kernels/sm120_dense2.py")
d3 = load("d3", sys.argv[1])
dev = torch.device("cuda")
SHAPES = [(1792, 5120), (2304, 5120), (4096, 1280), (5120, 1152), (5120, 4096), (16384, 1280), (12800, 6144), (5120, 15360)]
MS = [1, 3, 6, 9, 12, 16, 20, 24, 32, 40, 48, 64, 72, 96, 112, 128]
REPS = 12


def bench(fns):
    for f in fns[:3]:
        f()
    torch.cuda.synchronize()
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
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
    for _ in range(5):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3 / REPS)
    return sorted(ts)[2]


worst = 0.0; tot2 = tot3 = 0.0
for N, K in SHAPES:
    n = max(2, (320 << 20) // (N * K) + 1)
    ws = [(torch.randint(0, 0x7E, (N, K), dtype=torch.uint8, device=dev) | (torch.randint(0, 2, (N, K), dtype=torch.uint8, device=dev) << 7)).view(torch.float8_e4m3fn) for _ in range(n)]
    ss = [torch.randint(118, 128, (N, K // 32), dtype=torch.uint8, device=dev) for _ in range(n)]
    line = []
    for M in MS:
        xs = [(torch.randn(M, K, device=dev) * 0.5).to(torch.bfloat16) for _ in range(n)]
        y2 = d2.gemv(xs[0], ws[0], ss[0]).float(); y3 = d3.gemv(xs[0], ws[0], ss[0]).float()
        # graph replay twice must give identical results (counters re-armed)
        rel = ((y2 - y3).abs().max() / y2.abs().max()).item()
        worst = max(worst, rel)
        t2 = bench([lambda i=i: d2.gemv(xs[i], ws[i], ss[i]) for i in range(n)] * (REPS // n + 1))
        t3 = bench([lambda i=i: d3.gemv(xs[i], ws[i], ss[i]) for i in range(n)] * (REPS // n + 1))
        y3b = d3.gemv(xs[0], ws[0], ss[0]).float()
        assert torch.equal(y3, y3b), "dense3 not deterministic"
        tot2 += t2; tot3 += t3
        line.append(f"{M}:{t2 / t3:4.2f}")
    print(f"N {N:5d} K {K:5d} | speedup by M " + " ".join(line), flush=True)
    del ws, ss; torch.cuda.empty_cache()
print(f"worst rel diff dense3 vs dense2 {worst:.2e} | sum of times dense2 {tot2:.0f} us dense3 {tot3:.0f} us ({tot2 / tot3:.3f}x)")
print("CHECK_DONE")
