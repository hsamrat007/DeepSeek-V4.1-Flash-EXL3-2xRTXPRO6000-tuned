"""Critical-path view of a vLLM torch-profiler trace (one rank): per decode step, GPU busy vs idle, per-stream busy time, and
for the main (longest-busy) stream the time per kernel family. Kernel families: the first word of the demangled name.
Usage: python3 trace_steps.py <trace.json> [n_steps_to_skip]"""
import json, re, sys
from collections import defaultdict

path = sys.argv[1]
tr = json.load(open(path))
ev = [e for e in tr["traceEvents"] if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
ev.sort(key=lambda e: e["ts"])
print(f"{len(ev)} GPU events, span {(ev[-1]['ts'] + ev[-1]['dur'] - ev[0]['ts']) / 1e3:.1f} ms")


def fam(n):
    n = re.sub(r"^void ", "", n)
    n = re.sub(r"\(.*", "", n)
    n = re.sub(r"<.*", "", n)
    return n.split("::")[-1][:48]


# step boundaries: the MoE transfer kernel of the first layer is not identifiable; use the drafter flat kernel (3 per step)
mark = [e for e in ev if "exl3_moe_flat_kernel" in e["name"]]
starts = [mark[i]["ts"] for i in range(0, len(mark), 3)]
print(f"{len(starts)} drafter-MoE triples (~steps)")
if len(starts) < 4:
    sys.exit(0)
step_ms = [(starts[i + 1] - starts[i]) / 1e3 for i in range(len(starts) - 1)]
print("step length ms: median %.2f, min %.2f, max %.2f" % (sorted(step_ms)[len(step_ms) // 2], min(step_ms), max(step_ms)))

skip = int(sys.argv[2]) if len(sys.argv) > 2 else 2
t0, t1 = starts[skip], starts[-2]
win = [e for e in ev if t0 <= e["ts"] < t1]
nsteps = len(starts) - 2 - skip
span = (t1 - t0) / nsteps
# union busy
busy = 0.0; cur_s = cur_e = None
for e in win:
    s, d = e["ts"], e["ts"] + e["dur"]
    if cur_e is None or s > cur_e:
        if cur_e is not None:
            busy += cur_e - cur_s
        cur_s, cur_e = s, d
    else:
        cur_e = max(cur_e, d)
busy += cur_e - cur_s
print(f"window {nsteps} steps: {span / 1e3:.2f} ms/step, GPU busy (any stream) {busy / nsteps / 1e3:.2f} ms/step, idle {(span - busy / nsteps) / 1e3:.2f}")
by_stream = defaultdict(float); by_stream_n = defaultdict(int)
for e in win:
    st = e.get("args", {}).get("stream", -1)
    by_stream[st] += e["dur"]; by_stream_n[st] += 1
for st, d in sorted(by_stream.items(), key=lambda kv: -kv[1]):
    print(f"  stream {st}: busy {d / nsteps / 1e3:6.2f} ms/step, {by_stream_n[st] / nsteps:6.1f} kernels/step")
main = max(by_stream, key=by_stream.get)
fams = defaultdict(float); famn = defaultdict(int)
for e in win:
    if e.get("args", {}).get("stream", -1) == main:
        fams[fam(e["name"])] += e["dur"]; famn[fam(e["name"])] += 1
print(f"main stream {main}: kernel families, ms/step")
for f, d in sorted(fams.items(), key=lambda kv: -kv[1])[:28]:
    print(f"  {d / nsteps / 1e3:6.3f}  {famn[f] / nsteps:6.1f}x  {f}")
# gaps on the main stream (time between consecutive main-stream kernels)
ms = [e for e in win if e.get("args", {}).get("stream", -1) == main]
gaps = defaultdict(float)
for a, b in zip(ms, ms[1:]):
    g = b["ts"] - (a["ts"] + a["dur"])
    if g > 0:
        gaps[fam(b["name"])] += g
tot_gap = sum(gaps.values())
print(f"main-stream gaps: {tot_gap / nsteps / 1e3:.2f} ms/step; largest, by the kernel that ends the gap:")
for f, d in sorted(gaps.items(), key=lambda kv: -kv[1])[:10]:
    print(f"  {d / nsteps / 1e3:6.3f}  {f}")

# idle gaps of the whole GPU (no kernel on any stream), attributed to the kernel that ends them
idle_by = defaultdict(float); idle_n = defaultdict(int); cur_e = None; prev = None
first_of_step = set(starts)
step_gap = 0.0
for e in win:
    s, d = e["ts"], e["ts"] + e["dur"]
    if cur_e is not None and s > cur_e:
        g = s - cur_e
        k = fam(e["name"]) + ("  [after " + fam(prev["name"]) + "]" if prev is not None else "")
        idle_by[k] += g; idle_n[k] += 1
    if cur_e is None or d > cur_e:
        cur_e = d; prev = e
print("whole-GPU idle gaps, ms/step, by (kernel that ends the gap) [kernel that ended last]:")
for k, d in sorted(idle_by.items(), key=lambda kv: -kv[1])[:14]:
    print(f"  {d / nsteps / 1e3:6.3f}  {idle_n[k] / nsteps:5.1f}x  {k}")
