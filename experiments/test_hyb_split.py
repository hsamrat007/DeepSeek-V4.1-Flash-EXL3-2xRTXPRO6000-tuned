"""Offline check of the hybrid split kernel (hyb_append.py) against a Python reference. Needs one GPU (tiny tensors).
Run in the serving image: python3 test_hyb_split.py /path/to/hyb_append.py"""
import logging, os, sys, random
import torch

os.environ["EXL3_CPU_HYB"] = "0"   # do not patch _HostExpertCache
# Triton needs the kernel source in a real file: write stubs + hyb_append.py as a module and import it
_mod = "/tmp/_hybmod_test.py"
with open(_mod, "w") as f:
    f.write("import os, logging, torch\nlogger = logging.getLogger('t')\nclass _HostExpertCache:\n    pass\n"
            "_CPU_RT = None\n_EXL3_SIDE_STREAMS = {}\n_CPU_RESERVE_SMS = 8\n")
    f.write(open(sys.argv[1]).read())
sys.path.insert(0, "/tmp")
import _hybmod_test
ns = vars(_hybmod_test)
dev = torch.device("cuda", 0)
spec = "1:1,9:2,33:3,65:5,97:7"
tab = ns["_hyb_parse"](spec)
assert tab[0] == 0 and tab[1] == 1 and tab[8] == 1 and tab[9] == 2 and tab[64] == 3 and tab[65] == 5 and tab[128] == 7
ns["_HYB_TAB"][dev] = torch.tensor(tab, dtype=torch.int32, device=dev)

rng = random.Random(5)
bad = 0
for it in range(3000):
    n_exp = rng.choice([384, 128, 256, 7])
    N = n_exp + 1
    T = rng.randint(1, 128)
    c = []
    for e in range(N):
        v = rng.choice([0, 0, 0, 1, 1, 2, 3, rng.randint(1, 20)])
        c.append(v if rng.random() < 0.3 else -v)
    if rng.random() < 0.5:
        c[-1] = -abs(c[-1])
    cold = torch.tensor(c, dtype=torch.long, device=dev)
    cpu, gpu = ns["_hyb_split_counts"](cold, T)
    P = tab[min(T, 128)]
    act = [(c[e], e) for e in range(N - 1) if c[e] > 0]
    act.sort(key=lambda x: (-x[0], x[1]))
    sel = {e for _, e in act[:P]}
    rc = [(-abs(c[e]) if e in sel else c[e]) for e in range(N)]
    rg = [(c[e] if e in sel else -abs(c[e])) for e in range(N)]
    if cpu.tolist() != rc or gpu.tolist() != rg:
        bad += 1
        if bad < 4:
            print("mismatch", it, n_exp, T, P)
    # invariants: |counts| preserved; each cold route on exactly one of cpu/gpu
    assert all(abs(a) == abs(b) == abs(x) for a, b, x in zip(cpu.tolist(), gpu.tolist(), c))
print("cases 3000 bad", bad)
# graph capture + live table update
g = torch.cuda.CUDAGraph()
cold = torch.tensor([3, 1, 2, -4, 5, 0, -1], dtype=torch.long, device=dev)
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    ns["_hyb_split_counts"](cold, 40)
torch.cuda.current_stream().wait_stream(s)
with torch.cuda.graph(g):
    cpu, gpu = ns["_hyb_split_counts"](cold, 40)
g.replay(); torch.cuda.synchronize()
print("graph P=3:", cpu.tolist(), gpu.tolist())
assert gpu.tolist() == [3, -1, 2, -4, 5, 0, -1] and cpu.tolist() == [-3, 1, -2, -4, -5, 0, -1]
ns["_HYB_TAB"][dev].copy_(torch.tensor(ns["_hyb_parse"]("1:1"), dtype=torch.int32))
g.replay(); torch.cuda.synchronize()
print("graph P=1:", cpu.tolist(), gpu.tolist())
assert gpu.tolist() == [-3, -1, -2, -4, 5, 0, -1] and cpu.tolist() == [3, 1, 2, -4, -5, 0, -1]
print("OK" if bad == 0 else "FAILED")
