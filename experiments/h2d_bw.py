"""Pinned host -> GPU copy bandwidth on both GPUs at once for SECS seconds (one copy stream per GPU), to test whether host DRAM
has bandwidth left beyond what the CPU expert pools pull. Usage: python3 h2d_bw.py [secs] [MiB per copy]"""
import sys, threading, time
import torch

SECS = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
MB = int(sys.argv[2]) if len(sys.argv) > 2 else 256
res = {}


def run(dev):
    torch.cuda.set_device(dev)
    src = torch.empty(MB << 20, dtype=torch.uint8, pin_memory=True)
    src.fill_(1)
    dst = torch.empty(MB << 20, dtype=torch.uint8, device=f"cuda:{dev}")
    s = torch.cuda.Stream(dev)
    with torch.cuda.stream(s):
        for _ in range(3):
            dst.copy_(src, non_blocking=True)
        s.synchronize()
        n = 0; t0 = time.perf_counter()
        while time.perf_counter() - t0 < SECS:
            for _ in range(8):
                dst.copy_(src, non_blocking=True)
            s.synchronize(); n += 8
        dt = time.perf_counter() - t0
    res[dev] = n * (MB << 20) / dt / 1e9


th = [threading.Thread(target=run, args=(d,)) for d in range(torch.cuda.device_count())]
for t in th: t.start()
for t in th: t.join()
print("H2D GB/s per GPU:", {k: round(v, 1) for k, v in sorted(res.items())}, "total", round(sum(res.values()), 1))
