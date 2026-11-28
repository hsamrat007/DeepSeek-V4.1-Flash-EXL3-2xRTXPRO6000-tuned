"""Time the xmoe group kernel on host-RAM (pinned, UVA) experts, the PCIe leg of the CPU/PCIe hybrid, for a few SM budgets and
expert counts. Random 3-bit MUL1 trellis rows; timing only. Run in the serving image on an idle GPU (needs ~200 MB of VRAM):
  python3 bench_pcie_group.py [tokens] [rows_per_expert]"""
import sys, time
import torch

sys.path.insert(0, "/opt/recipe/kernels/build/xmoe_bulk")
import xmoe_bulk as X

T = int(sys.argv[1]) if len(sys.argv) > 1 else 64
M = int(sys.argv[2]) if len(sys.argv) > 2 else 2
H, I, NE, PMAX = 5120, 1152, 384, 40   # 40 x 6.6 MB host experts, rotated: more than the GPU L2
dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
g = torch.Generator().manual_seed(3)


def pinned(shape):
    t = torch.randint(-32768, 32767, shape, dtype=torch.int16, generator=g)
    return t.pin_memory()


host = []
for e in range(PMAX):
    host.append((pinned((H // 16, I // 16, 48)), pinned((H // 16, I // 16, 48)), pinned((I // 16, H // 16, 48))))
suh_h = (torch.randint(0, 2, (H,), generator=g).half() * 2 - 1).to(dev) * 0.05
svh_i = (torch.randint(0, 2, (I,), generator=g).half() * 2 - 1).to(dev) * 0.05
suh_i = svh_i.clone(); svh_h = suh_h.clone()


def ptrs(which, rot=0):
    out = []
    for e in range(NE):
        h = host[(e + rot) % PMAX]
        if which == "g": out.append(h[0].data_ptr())
        elif which == "u": out.append(h[1].data_ptr())
        elif which == "d": out.append(h[2].data_ptr())
        elif which in ("gs", "us"): out.append(suh_h.data_ptr())
        elif which in ("gv", "uv"): out.append(svh_i.data_ptr())
        elif which == "ds": out.append(suh_i.data_ptr())
        elif which == "dv": out.append(svh_h.data_ptr())
    return torch.tensor(out, dtype=torch.int64, device=dev)


ROT = [{k: ptrs(k, r * 8) for k in ("g", "gs", "gv", "u", "us", "uv", "d", "ds", "dv")} for r in range(5)]
xh = (torch.randn(T, H, device=dev) * 0.5).half()
out = torch.zeros(T, H, device=dev, dtype=torch.float32)
conc = 4
temps = [torch.empty((conc, 2048, H), dtype=torch.float16, device=dev), torch.empty((conc, 2048, H), dtype=torch.float16, device=dev),
         torch.empty((conc, 2048, I), dtype=torch.float16, device=dev), torch.empty((conc, 2048, I), dtype=torch.float16, device=dev)]


def run(n_sel, sms, reps=30):
    # experts 0..n_sel-1 selected (M rows each), the rest 0 rows
    cnt = torch.zeros(NE + 1, dtype=torch.long)
    cnt[:n_sel] = M
    R = int(cnt.sum())
    tok = torch.tensor([(j * 7) % T for j in range(R)], dtype=torch.long, device=dev)
    w = torch.full((R,), 0.2, dtype=torch.float16, device=dev)
    cnt = cnt.to(dev)
    gconc = sms // 8
    tt = [t[:gconc] for t in temps]
    A = [(xh, out, cnt, tok, w, *tt, 0, 3, 3, 3, P["g"], P["gs"], P["gv"], P["u"], P["us"], P["uv"], P["d"], P["ds"], P["dv"],
          False, True, False, True, False, True, 0.0, -1) for P in ROT]
    X.xmoe_set_lock_slot(1); X.xmoe_set_sm_budget(sms); X.xmoe_set_force_group(1)
    try:
        for r in range(3):
            X.exl3_moe(*A[r % 5])
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for r in range(reps):
            X.exl3_moe(*A[r % 5])
        e1.record(); torch.cuda.synchronize()
    finally:
        X.xmoe_set_force_group(0); X.xmoe_set_sm_budget(0); X.xmoe_set_lock_slot(0)
    us = e0.elapsed_time(e1) / reps * 1e3
    gb = n_sel * 3 * (H // 16) * (I // 16) * 48 * 2 / 1e9
    return us, gb / (us / 1e6)


print(f"T {T}, {M} rows per expert; columns: SMs | experts: us (GB/s)")
for sms in (8, 16, 24, 32):
    line = []
    for n in (1, 2, 4, 8):
        us, bw = run(n, sms)
        line.append(f"{n}: {us:7.1f} ({bw:4.1f})")
    print(f"{sms:3d} SMs | " + " | ".join(line), flush=True)
