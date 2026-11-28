"""Offline check of the DS41_DYNSD_GRAPHS hook against vLLM's real _init_candidates / dispatch (run inside the serving image).
Usage: python3 test_dynsd_graphs.py <sitecustomize.py> '<schedule json>' <k_max> <max_num_seqs> '<capture sizes>'
For every batch size b the schedule can produce, dispatch must return a FULL graph of the right tier with enough requests,
with and without the hook (stock shows the gaps)."""
import json, sys, types

hook_path, sched, kmax, mseqs, sizes = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sizes = sorted(int(x) for x in sizes.split())

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import cudagraph_utils as cgu
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

orig_init = cgu.CudaGraphManager._init_candidates


def make(decode_query_len):
    spec = types.SimpleNamespace(num_speculative_tokens_per_batch_size=sched, uses_dynamic_speculative_decoding=lambda: True)
    vc = types.SimpleNamespace(speculative_config=spec, num_speculative_tokens=kmax,
                               cache_config=types.SimpleNamespace(use_kda_recoverssm=False))
    m = object.__new__(cgu.CudaGraphManager)
    m.vllm_config = vc
    m.max_num_reqs = mseqs
    m.compilation_config = types.SimpleNamespace(cudagraph_capture_sizes=sizes, max_cudagraph_capture_size=max(sizes))
    m.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    m.decode_query_len = decode_query_len
    m.varlen_decode = False
    m.ubatch_runner = None
    m.lora_capture_cases = [0]
    m._lora_dispatch_map, m._max_lora_case = {}, 0
    m._candidates, m._capture_descs = {}, {}
    m._graphs_captured = True
    return m


def check(label, m):
    dense = build_dynamic_sd_schedule_lookup(sched, vllm_max_batch_size=mseqs, vllm_num_speculative_tokens=kmax)
    descs = [d for v in m._capture_descs.values() for d in v]
    bad = []
    for b in range(1, mseqs + 1):
        q = dense[b] + 1
        d = m.dispatch(b, b * q, q, 0, None)
        if d.cg_mode != CUDAGraphMode.FULL:
            bad.append(f"b={b} q={q}: EAGER")
        elif d not in descs:
            bad.append(f"b={b}: desc not captured")
    tiers = {}
    for d in descs:
        tiers.setdefault(d.uniform_token_count, []).append(d.num_tokens)
    print(f"{label}: {len(descs)} graphs {dict((q, sorted(v)) for q, v in sorted(tiers.items()))}")
    print(f"   {'all batch sizes 1..%d get a FULL graph' % mseqs if not bad else 'PROBLEMS: ' + '; '.join(bad)}")
    return not bad


stock = make(kmax + 1); orig_init(stock)
check("stock", stock)
src = open(hook_path).read()
if "# ===== DS41_DYNSD_GRAPHS=1" in src:   # the full sitecustomize.py: run only its DS41_DYNSD_GRAPHS block
    src = src[src.index("# ===== DS41_DYNSD_GRAPHS=1"):]
    if "# ===== DS41_LIVE_SD_FILE" in src:
        src = src[:src.index("# ===== DS41_LIVE_SD_FILE")]
exec(src.replace('_oDS.environ.get("DS41_DYNSD_GRAPHS", "0") == "1"', "True"))
hooked = make(kmax + 1); cgu.CudaGraphManager._init_candidates(hooked)
ok = check("hook ", hooked)
drafter = make(kmax); cgu.CudaGraphManager._init_candidates(drafter)   # fixed query length: must be left alone
d_stock = make(kmax); orig_init(d_stock)
same = [d for v in drafter._capture_descs.values() for d in v] == [d for v in d_stock._capture_descs.values() for d in v]
print(f"drafter manager untouched: {same}")
sys.exit(0 if ok and same else 1)
