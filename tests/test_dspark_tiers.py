"""Offline check of DS41_DSPARK_TIERS graph bookkeeping inside the serving image: per-tier drafter managers (one query length
each) pruned to the batch sizes the tier serves must still dispatch a FULL graph for every batch size of that tier.
Usage: python3 test_dspark_tiers.py <speculator.py> '<schedule json>' <k_max> <max_num_seqs> '<capture sizes>'"""
import json, os, sys, types

os.environ["DS41_DSPARK_TIERS"] = "1"
for k in ("DS41_N207", "DS41_N214", "DS41_N220", "DS41_N219", "DS41_N216"):
    os.environ.pop(k, None)          # the recipe hooks are not under test here
path, sched, kmax, mseqs, sizes = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sizes = sorted(int(x) for x in sizes.split())

import importlib.util
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import cudagraph_utils as cgu
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

spec = importlib.util.spec_from_file_location("dspark_speculator_under_test", path)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
g = mod.__dict__
assert "_tier_prune" in g, "tier block not installed"


def make(q):
    sc = types.SimpleNamespace(num_speculative_tokens_per_batch_size=sched, uses_dynamic_speculative_decoding=lambda: True)
    vc = types.SimpleNamespace(speculative_config=sc, num_speculative_tokens=kmax,
                               cache_config=types.SimpleNamespace(use_kda_recoverssm=False))
    m = object.__new__(cgu.CudaGraphManager)
    m.vllm_config = vc; m.max_num_reqs = mseqs
    m.compilation_config = types.SimpleNamespace(cudagraph_capture_sizes=sizes, max_cudagraph_capture_size=max(sizes))
    m.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY; m.decode_query_len = q; m.varlen_decode = False
    m.ubatch_runner = None; m.lora_capture_cases = [0]; m._lora_dispatch_map, m._max_lora_case = {}, 0
    m._candidates, m._capture_descs = {}, {}; m._graphs_captured = True
    cgu.CudaGraphManager._init_candidates(m)
    return m


dense = build_dynamic_sd_schedule_lookup(sched, vllm_max_batch_size=mseqs, vllm_num_speculative_tokens=kmax)
maxb = {}
for b in range(1, len(dense)):
    maxb[dense[b]] = max(maxb.get(dense[b], 0), b)
LIVE = int(os.environ.get("DS41_LIVE_SD_UPTO", "0") or 0)   # same bump as speculator._tier_setup
if LIVE:
    maxb = {k: max(v, min(LIVE, mseqs)) for k, v in maxb.items()}
ok = True
for k, mb in sorted(maxb.items()):
    m = make(k)                       # DSpark samples from the anchor: query block = k tokens
    n0, n1 = g["_tier_prune"](m, mb)
    descs = [d for v in m._capture_descs.values() for d in v]
    bad = []
    for b in range(1, mseqs + 1):
        if dense[b] != k and not (LIVE and b <= LIVE):
            continue
        d = m.dispatch(b, b * k, k, 0, None)
        if d.cg_mode != CUDAGraphMode.FULL or d not in descs:
            bad.append(b)
    ok &= not bad
    print(f"k={k} serves batch <= {mb}: graphs {n0} -> {n1} {sorted(d.num_tokens for d in descs)}; "
          f"{'all its batch sizes have a FULL graph' if not bad else 'MISSING for ' + str(bad)}")
sys.exit(0 if ok else 1)
