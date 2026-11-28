"""CPU expert pool bench (no GPU): drives libcpuexp_rt.so through its mailbox with synthetic decode jobs, like the GPU publish
kernel does, and reports the runtime's own per-job profile (wall, phase 1, phase-1 skew across pool threads).

Run inside the serving image, one process per TP-rank pool (both at once to share DRAM like serving):
  python3 cpuexp_bench.py <libdir> <cpus> <out.json> [--rowcost N] [--scen name,...] [--jobs N] [--dump file.npy]
Random 3-bit trellis rows for NEXP host experts (DRAM-resident: 64 x 6.6 MB >> L3), random routes per scenario (fixed seed).
"""
import argparse, ctypes as C, json, os, sys, time
import numpy as np

sys.path.insert(0, "/opt/recipe/cpuexp")
import cpuexp_rt as CR

ap = argparse.ArgumentParser()
ap.add_argument("libdir"); ap.add_argument("cpus"); ap.add_argument("out")
ap.add_argument("--rowcost", type=int, default=-1, help="cfg.reserved[2] (new schedule knob); -1 = leave 0")
ap.add_argument("--sched", type=int, default=2)
ap.add_argument("--scen", default="s1,s4,s16,s16u,s32")
ap.add_argument("--jobs", type=int, default=600)
ap.add_argument("--nexp", type=int, default=64)
ap.add_argument("--dump", default="")
ap.add_argument("--start-at", type=float, default=0.0, help="wall-clock time to start (sync two processes)")
ap.add_argument("--main-cpu", type=int, default=-1, help="pin this (polling) thread here, off the pool cores")
a = ap.parse_args()

H, I, MAXT, MAXR = 5120, 1152, 128, 768
L = CR.load_rt(a.libdir)
cfg = CR.default_cfg(H=H, I=I, max_T=MAXT, max_rows=MAXR, prec=2, rank=7, sched=a.sched, prof_every=1 << 30, pf_lines=2048,
                     hilo_max_m=2, g1=1, g3=0, kch_kb=24, barrier=2)
if a.rowcost >= 0:
    cfg.reserved[2] = a.rowcost
cpus = CR.parse_cpus(a.cpus)
rt = CR.CpuRuntime(L, cfg, cpus)
if a.main_cpu >= 0:
    os.sched_setaffinity(0, {a.main_cpu})

rng = np.random.default_rng(1234)
NE = 384
host_ids = sorted(rng.choice(NE, a.nexp, replace=False).tolist())
keep = []
descs = [CR.CeExpertDesc() for _ in range(NE)]
for e in host_ids:
    g = rng.integers(0, 65536, size=(H // 16, I // 16, 48), dtype=np.uint16)
    u = rng.integers(0, 65536, size=(H // 16, I // 16, 48), dtype=np.uint16)
    d = rng.integers(0, 65536, size=(I // 16, H // 16, 48), dtype=np.uint16)
    sv = [(rng.choice([-1.0, 1.0], n) * 0.05).astype(np.float16) for n in (H, I, H, I, I, H)]
    keep += [g, u, d] + sv
    descs[e] = CR.CeExpertDesc(g_tr=g.ctypes.data, u_tr=u.ctypes.data, d_tr=d.ctypes.data,
                               g_suh=sv[0].ctypes.data, g_svh=sv[1].ctypes.data, u_suh=sv[2].ctypes.data,
                               u_svh=sv[3].ctypes.data, d_suh=sv[4].ctypes.data, d_svh=sv[5].ctypes.data)
rt.register(0, descs, 0)

mb = rt.mbox; off = rt.off
u32 = lambda o, n: np.frombuffer((C.c_uint32 * n).from_address(mb + o), dtype=np.uint32)
ready = u32(off["ready"], CR.MAX_SLOTS)
done = u32(off["done"], CR.MAX_SLOTS * CR.DONE_STRIDE)
hdr = u32(off["hdr"], 16 + 4 * CR.MAX_JOBS)
hdr_i = hdr.view(np.int32); hdr_f = hdr.view(np.float32)
tok = np.frombuffer((C.c_int32 * MAXR).from_address(mb + off["tok"]), dtype=np.int32)
wts = np.frombuffer((C.c_float * MAXR).from_address(mb + off["w"]), dtype=np.float32)
xin = np.frombuffer((C.c_uint16 * (MAXT * H)).from_address(mb + off["x"]), dtype=np.uint16)
res0 = np.frombuffer((C.c_float * (MAXT * H)).from_address(mb + off["res0"]), dtype=np.float32).reshape(MAXT, H)
xin[:] = (rng.standard_normal(MAXT * H) * 0.5).astype(np.float16).view(np.uint16)

# scenarios: (T tokens, experts per job (min, max), extra-rows factor, row skew alpha (small = skewed))
SCEN = {
    "s1": (6, (1, 4), 0.2, 1.0),       # 1 stream, k=5
    "s4": (16, (2, 6), 0.4, 0.7),      # 4 streams, k=3
    "s16": (64, (5, 10), 0.8, 0.5),    # 16 streams: ~7.5 experts, ~13 rows per job (serving profile)
    "s16u": (64, (5, 10), 0.0, 1.0),   # same experts, one row each (no row imbalance)
    "s32": (128, (10, 22), 1.0, 0.5),  # 32 streams
}


def make_jobs(name, n, seed):
    T, (lo, hi), extra, alpha = SCEN[name]
    r = np.random.default_rng(seed)
    jobs = []
    for _ in range(n):
        ne = int(r.integers(lo, hi + 1))
        ex = sorted(r.choice(host_ids, ne, replace=False).tolist())
        m = np.ones(ne, dtype=int)
        add = int(round(extra * ne * r.uniform(0.5, 1.5)))
        if add:
            p = r.dirichlet([alpha] * ne)
            m += r.multinomial(add, p)
        m = np.minimum(m, T)
        rows_t, rows_w = [], []
        for mi in m:
            rows_t.append(np.sort(r.choice(T, mi, replace=False)).astype(np.int32))
            rows_w.append(r.uniform(0.05, 0.4, mi).astype(np.float32))
        jobs.append((T, ex, m.tolist(), np.concatenate(rows_t), np.concatenate(rows_w)))
    return jobs


def run_job(T, ex, m, tk, w):
    R = int(sum(m))
    hdr[0] = 0; hdr[1] = len(ex); hdr[2] = R; hdr[3] = T; hdr_f[4] = 0.0; hdr[5] = 0; hdr[6] = 0
    row0 = 0
    for j, (e, mi) in enumerate(zip(ex, m)):
        b = 16 + 4 * j
        hdr_i[b] = e; hdr_i[b + 1] = row0; hdr_i[b + 2] = mi; hdr_i[b + 3] = 0
        row0 += mi
    tok[:R] = tk; wts[:R] = w
    ready[0] = 1
    t0 = time.perf_counter()
    while done[0] != 1:
        if time.perf_counter() - t0 > 5:
            raise RuntimeError("job timeout")
    done[0] = 0
    return int(hdr[6])


def pdelta(p0, p1):
    out = {}
    for k in ("skew_ns", "skew_n", "jobs"):
        out[k] = p1["global"][k] - p0["global"][k]
    tot = {k: 0 for k in CR.PROF_BUCKET}
    for b0, b1 in zip(p0["buckets"], p1["buckets"]):
        for k in CR.PROF_BUCKET:
            tot[k] += b1[k] - b0[k]
    n = max(1, tot["cnt"])
    return {"jobs": tot["cnt"], "wall_us": tot["wall_ns"] / n / 1e3, "ph1_us": tot["ph1_ns"] / n / 1e3,
            "ph34_us": tot["ph34_ns"] / n / 1e3, "ph0_us": tot["ph0_ns"] / n / 1e3, "ph2_us": tot["ph2_ns"] / n / 1e3,
            "rows": tot["rows"] / n, "skew_us": out["skew_ns"] / max(1, out["skew_n"]) / 1e3}


if a.start_at:
    while time.time() < a.start_at:
        time.sleep(0.01)
# warm up: page in every expert row (first touch)
for j in make_jobs("s16u", 40, 99):
    run_job(*j)
results = {}
dumps = []
for si, name in enumerate(a.scen.split(",")):
    jobs = make_jobs(name, a.jobs, 1000 + si)
    p0 = rt.prof(); st = 0; t0 = time.perf_counter()
    for j in jobs:
        if a.dump:
            res0[:j[0]] = 0.0
        st |= run_job(*j)
        if a.dump and len(dumps) < 200:
            T = j[0]
            dumps.append(res0[:T].copy())
    dt = time.perf_counter() - t0
    r = pdelta(p0, rt.prof()); r["loop_us"] = dt / len(jobs) * 1e6; r["status"] = st
    results[name] = r
    print(f"{name:5s} jobs {r['jobs']:4d} rows/job {r['rows']:5.1f} | wall {r['wall_us']:7.1f} us  ph0 {r['ph0_us']:5.1f}  "
          f"ph1 {r['ph1_us']:7.1f}  ph2 {r['ph2_us']:5.1f}  ph34 {r['ph34_us']:6.1f}  skew {r['skew_us']:6.1f} | loop {r['loop_us']:7.1f} "
          f"status {st}", flush=True)
st = rt.stats()
results["_stats"] = {k: st[k] for k in ("jobs", "rescues", "errors", "degraded")}
print("stats", results["_stats"], flush=True)
if a.dump:
    np.save(a.dump + f".c{cpus[0]}.npy", np.concatenate([d.ravel() for d in dumps]))
json.dump(results, open(a.out, "w"), indent=1)
rt.close()
