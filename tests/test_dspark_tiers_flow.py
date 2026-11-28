"""Flow test of DS41_DSPARK_TIERS (inside the serving image, no GPU): propose before init (profile / dummy runs), init of the
per-tier managers, capture per tier, then propose at each k. DFlash's own init/capture/propose are replaced by recorders.
Usage: python3 test_dspark_tiers_flow.py <speculator.py>"""
import os, sys, types

os.environ["DS41_DSPARK_TIERS"] = "1"
for k in ("DS41_N207", "DS41_N214", "DS41_N220", "DS41_N219", "DS41_N216"):
    os.environ.pop(k, None)
import importlib.util, torch
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dfs

spec = importlib.util.spec_from_file_location("dspark_speculator_flow", sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
S = mod.DSparkSpeculator
log = []


class FakeMgr:
    def __init__(self, q):
        self.q = q; self._capture_descs = {}; self._candidates = {}


def fake_init(self, mode):
    self.query_cudagraph_manager = FakeMgr(self.num_query_per_req)


def fake_capture(self):
    log.append(("capture", self.num_speculative_steps, self.num_query_per_req, self.query_cudagraph_manager.q,
                int(self._anchor_idx[1])))


def fake_propose(self, *a, num_speculative_tokens=None, **kw):
    m = self.query_cudagraph_manager
    log.append(("propose", num_speculative_tokens, self.num_speculative_steps, self.num_query_per_req, m.q if m else None,
                int(self._anchor_idx[1])))
    return None


dfs.DFlashSpeculator.init_cudagraph_manager = fake_init
dfs.DFlashSpeculator.capture = fake_capture
dfs.DFlashSpeculator.propose = fake_propose

o = object.__new__(S)
sc = types.SimpleNamespace(num_speculative_tokens_per_batch_size=[[1, 2, 5], [3, 16, 3]],
                           uses_dynamic_speculative_decoding=lambda: True)
o.vllm_config = types.SimpleNamespace(speculative_config=sc)
o.num_speculative_steps = 5; o.num_query_per_req = 5; o.sample_from_anchor = True
o.max_num_reqs = 16; o.device = torch.device("cpu")
o._anchor_idx = torch.arange(16) * 5
o.query_cudagraph_manager = None

S.propose(o, num_speculative_tokens=None, dummy_run=True)      # profile run: before any manager exists
S.init_cudagraph_manager(o, None)
S.capture(o)
for k in (5, 3, 3, 5, None):
    S.propose(o, num_speculative_tokens=k)
for r in log:
    print(r)
exp = [("propose", None, 5, 5, None, 5), ("capture", 3, 3, 3, 3), ("capture", 5, 5, 5, 5),
       ("propose", 5, 5, 5, 5, 5), ("propose", 3, 3, 3, 3, 3), ("propose", 3, 3, 3, 3, 3), ("propose", 5, 5, 5, 5, 5),
       ("propose", None, 5, 5, 5, 5)]
ok = log == exp
print("FLOW OK" if ok else f"FLOW MISMATCH, expected {exp}")
print("after: steps", o.num_speculative_steps, "query", o.num_query_per_req, "mgr q", o.query_cudagraph_manager.q)
sys.exit(0 if ok else 1)
