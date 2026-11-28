"""n216 form B: skip routed-MoE work for draft rows unlikely to survive, inside the fixed K5 step (2026-11-22, seat trim_n216).

Exact by construction: a draft row marked dead gets no MoE routes in the target graph (the gated routing prep sends its pairs to
the sentinel expert, as padding ids already go) AND the same flag marks its draft invalid for acceptance, so the accepted length of
a request never reaches a dead row. A live row never reads a dead row (dead rows are a suffix of each request's drafts; attention
is causal), so every committed token is the target's own choice from unchanged inputs.

Wiring (on cands/n219b's K5 path; stock adaptive verification stays OFF, so the graphs, the layout and form M are n219b's):
  drafter   a third captured drafter-graph set 'msc' = n219's fused greedy set 'ms' + the DSpark confidence head + one kernel that
            stores each request's running confidence product (survival) by request slot. Replayed instead of 'ms' when the form is on.
  mask      before a target FULL-graph replay of a batch with drafts: one kernel turns survival into dead[token row] (read by the
            gated prep inside the graph) and invalid[logit row] (read by acceptance): dead = local_pos >= 1 and not (survival of
            that draft >= alpha[n requests]). Survival never rises along a request, so dead rows are a suffix.
  accept    the invalid mask goes into the stock rejection sampler's invalid_drafts and into n219b's greedy acceptance
            (draft id -1), the stock way of pinning an accepted length; num_sampled and num_rejected come from the same kernels.
  null      alpha 0 / arm N: nothing is launched, the mask buffer is zero, the 'ms' set replays: n219b's step.

DS41_N216=forms   ship form: mask on every eligible step with DS41_N216_ALPHA ("n:alpha,..." keyed on request count).
DS41_N216=probe   arms cycle per block of DS41_N216_BLOCK decode steps (step counter only: identical on both TP ranks):
                  N null, B = DS41_N216_ALPHA, C = DS41_N216_ALPHA_C, SH = shadow steps (not timed):
                    ex  target graph replayed unmasked, then masked (the step continues on the masked run): committed tokens must be
                        min(unmasked accepted + 1, admitted + 1) with equal ids; live-row hidden states compared
                    aa  unmasked twice (sizes the repeat noise)
                    ctl (file <OUT>/ctl.on) shadow run with a MID-request mask (draft row 1 only): must differ
                  Per block and request count: steps, host interval between target replays, committed tokens, request-steps, dead
                  rows, dead pairs seen by the prep kernels, a dead-row digest (must agree across ranks). No content is logged.
"""
import json, os, sys, time

import numpy as np
import torch
import triton
import triton.language as tl

MODE = os.environ.get("DS41_N216", "")
OUT = os.environ.get("DS41_N216_OUT", "/n216out")
BLOCK = int(os.environ.get("DS41_N216_BLOCK", "48"))
CYCLE = tuple(a for a in os.environ.get("DS41_N216_CYCLE", "N,B,N,C,N,SH").split(",") if a)
ARMS = ("N", "B", "C", "SH")
MAXROWS = 512
NF = 8                       # counter fields per (arm, n): dead rows, digest, masked steps, tokens, request-steps, spare x3


def _parse_alpha(s):
    d = {}
    for part in s.replace(" ", "").split(","):
        if part:
            n, a = part.split(":")
            d[int(n)] = float(a)
    return d


ALPHA = {"B": _parse_alpha(os.environ.get("DS41_N216_ALPHA", "1:0.1,2:0.2")),
         "C": _parse_alpha(os.environ.get("DS41_N216_ALPHA_C", "1:0.2,2:0.4"))}
ALPHA["SH"] = ALPHA["B"]
for _a in CYCLE:
    assert _a in ARMS, f"n216: unknown arm {_a}"


_ALPHA_LIVE = {"path": os.environ.get("DS41_N216_ALPHA_FILE", ""), "n": 0, "mtime": None, "base": dict(ALPHA["B"])}


def _alpha_poll():
    """2026-11-28: DS41_N216_ALPHA_FILE ("n:alpha,..."; "reset" = the env value) re-read every 200 steps when its mtime changes."""
    L = _ALPHA_LIVE
    L["n"] += 1
    if not L["path"] or L["n"] % 200 != 1:
        return
    try:
        m = os.stat(L["path"]).st_mtime
    except OSError:
        return
    if m == L["mtime"]:
        return
    L["mtime"] = m
    try:
        txt = open(L["path"]).read().strip()
        tab = dict(L["base"]) if (not txt or txt == "reset") else _parse_alpha(txt)
        ALPHA["B"] = tab
        ALPHA["SH"] = tab
        _log(f"live alpha B <- {tab}")
    except Exception as e:
        _log(f"live alpha file ignored: {e!r}")


def alpha_for(arm, n):
    if arm == "B":
        _alpha_poll()
    tab = ALPHA.get(arm)
    if not tab:
        return 0.0
    ks = [k for k in tab if k <= n]
    return tab[max(ks)] if ks else 0.0


def _log(msg):
    print(f"[n216] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------------- kernels
@triton.jit
def _surv_kernel(conf_ptr, smap_ptr, surv_ptr, surv_stride, NSPEC: tl.constexpr):
    """Drafter graph: survival[slot, j] = prod_{i<=j} confidence[r, i] (fp32, sequential), slot = sample_idx_mapping[r, 0]."""
    r = tl.program_id(0)
    slot = tl.load(smap_ptr + r * NSPEC).to(tl.int64)
    s = tl.load(conf_ptr + r * NSPEC).to(tl.float32)
    tl.store(surv_ptr + slot * surv_stride, s)
    for j in tl.static_range(1, NSPEC):
        s = s * tl.load(conf_ptr + r * NSPEC + j).to(tl.float32)
        tl.store(surv_ptr + slot * surv_stride + j, s)


@triton.jit(do_not_specialize=["num_logits", "T", "alpha", "ctl", "coff"])
def _mask_kernel(surv_ptr, surv_stride, eim_ptr, elp_ptr, li_ptr, dead_ptr, inv_ptr, ctr_ptr, num_logits, T, alpha, ctl, coff,
                 NSPEC: tl.constexpr, BLOCK: tl.constexpr):
    """dead[token row] (int8, zero elsewhere in [0, T)) and invalid[logit row] (uint8) from the stored survival.
    A row at local position p >= 1 holds draft p; it is dead unless survival[slot, p - 1] >= alpha (NaN -> dead).
    ctl != 0: failing control, only local position 1 is dead (a mid-request mask)."""
    i = tl.arange(0, BLOCK)
    m = i < num_logits
    slot = tl.load(eim_ptr + i, mask=m, other=0).to(tl.int64)
    lp = tl.load(elp_ptr + i, mask=m, other=0).to(tl.int64)
    isd = m & (lp > 0) & (lp <= NSPEC)
    s = tl.load(surv_ptr + slot * surv_stride + lp - 1, mask=isd, other=1.0)
    live = s >= alpha
    dead = isd & (live == 0)
    dead = tl.where(ctl != 0, m & (lp == 1), dead)
    tl.store(inv_ptr + i, dead.to(tl.uint8), mask=m)
    tl.store(dead_ptr + i, tl.zeros((BLOCK,), tl.int8), mask=i < T)
    tok = tl.load(li_ptr + i, mask=m, other=0).to(tl.int64)
    tl.store(dead_ptr + tok, dead.to(tl.int8), mask=m & (tok < T))
    n = tl.sum(dead.to(tl.int64))
    dg = tl.sum(tl.where(dead, i + 1, 0).to(tl.int64))
    tl.store(ctr_ptr + coff, tl.load(ctr_ptr + coff) + n)
    tl.store(ctr_ptr + coff + 1, tl.load(ctr_ptr + coff + 1) + dg)
    tl.store(ctr_ptr + coff + 2, tl.load(ctr_ptr + coff + 2) + 1)


@triton.jit(do_not_specialize=["nr", "coff"])
def _tok_kernel(ns_ptr, ctr_ptr, nr, coff, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    m = i < nr
    v = tl.load(ns_ptr + i, mask=m, other=0).to(tl.int64)
    tl.store(ctr_ptr + coff + 3, tl.load(ctr_ptr + coff + 3) + tl.sum(v))
    tl.store(ctr_ptr + coff + 4, tl.load(ctr_ptr + coff + 4) + nr)


# ---------------------------------------------------------------------------------------------------------------- state
class _State:
    def __init__(self):
        self.ready = False
        self.enabled = True
        self.why_off = ""
        self.dev = None
        self.nspec = 5
        self.surv = None            # [max_reqs, nspec] fp32, +inf = no information (every draft live)
        self.dead = None            # [MAXROWS] int8, read by the gated prep inside target graphs
        self.inv8 = None            # [MAXROWS] uint8, invalid logit rows of the current step
        self.ctr = None             # int64 counters
        self.fresh = None           # np.bool_[max_reqs]: slot's survival was written by the last drafter replay that included it
        self.dirty = False          # dead buffer may be non-zero
        self.inv = None             # bool view of inv8 for the step being sampled (None = no cap)
        self.inv_used = False
        self.ib = None
        self.cur_slots = None
        self.was_fresh = False
        self.live = False           # inside a real (non-dummy) execute_model
        self.step = None            # record of the step whose target graph replayed (arm, n, kind, ...)
        self.k = -1                 # decode-with-drafts FULL-graph step counter (same on both ranks)
        self.blk = -1
        self.prev = None            # (k, blk, arm, n, t0, timed)
        self.host = {}              # n -> [steps, sum dt ms, sum dt^2]
        self.snap = None
        self.rank = None
        self.fh = None
        self.ctl = False
        self.warm = False
        self.sc = None              # sitecustomize module carrying _N216
        self.msc = 0
        self.counts = {}

    def cell(self, arm, n):
        return (ARMS.index(arm) * 9 + min(int(n), 8)) * NF


ST = _State()
G_PAIRS = len(ARMS) * 9 * NF       # prep's dead-pair counter cell
G_CTL = G_PAIRS + 8                # scratch cell for control masks (3 fields)
_ORIG = {}


def _rank():
    if ST.rank is None:
        try:
            from vllm.distributed import get_tensor_model_parallel_rank
            ST.rank = int(get_tensor_model_parallel_rank())
        except Exception:
            ST.rank = 0
    return ST.rank


def _emit(rec):
    if MODE != "probe":
        return
    if ST.fh is None:
        os.makedirs(OUT, exist_ok=True)
        ST.fh = open(os.path.join(OUT, f"n216-rank{_rank()}.jsonl"), "a")
    ST.fh.write(json.dumps(rec) + "\n")
    ST.fh.flush()


def _find_sc():
    if ST.sc is None:
        for name in ("sitecustomize",):
            m = sys.modules.get(name)
            if m is not None and hasattr(m, "_N216"):
                ST.sc = m
        if ST.sc is None:
            for m in list(sys.modules.values()):
                if m is not None and isinstance(getattr(m, "_N216", None), dict) and "dead" in m._N216:
                    ST.sc = m
                    break
    return ST.sc


def _alloc(spec):
    if ST.ready:
        return
    dev = spec.device
    ST.dev = dev
    ST.nspec = int(spec.num_speculative_steps)
    R = int(spec.max_num_reqs)
    ST.surv = torch.full((R, ST.nspec), float("inf"), dtype=torch.float32, device=dev)
    ST.dead = torch.zeros(MAXROWS, dtype=torch.int8, device=dev)
    ST.inv8 = torch.zeros(MAXROWS, dtype=torch.uint8, device=dev)
    ST.ctr = torch.zeros(G_CTL + 8, dtype=torch.int64, device=dev)
    ST.fresh = np.zeros(R, dtype=bool)
    sc = _find_sc()
    if sc is None:
        ST.enabled = False
        ST.why_off = "sitecustomize carries no _N216 gate (prep not gated)"
    else:
        sc._N216["dead"] = ST.dead
        sc._N216["ctr"] = ST.ctr[G_PAIRS:]
    ST.ready = True


# ---------------------------------------------------------------------------------------------------------------- drafter
def _conf_store(spec, num_reqs, head_hidden):
    """Inside the captured 'msc' drafter graph, after the fused greedy drafting: the stock confidence head on the same inputs the
    stock loop would hand it (head hidden of every draft position, Markov embedding of the token before it), then survival."""
    dm = spec.model
    n = spec.num_speculative_steps
    ns = num_reqs * n
    sample_hidden = head_hidden[spec.sample_indices[:ns]]
    anchor = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]].to(torch.int64)
    prev = torch.cat([anchor.view(num_reqs, 1), spec.draft_tokens[:num_reqs, : n - 1].to(torch.int64)], dim=1).reshape(-1)
    conf = dm.compute_confidence(sample_hidden, dm.markov_embed(prev)).reshape(-1)
    assert conf.shape[0] == ns and conf.is_contiguous()
    _surv_kernel[(num_reqs,)](conf, spec.sample_idx_mapping, ST.surv, ST.surv.stride(0), NSPEC=n, num_warps=1)


def _msc_ok(spec):
    why = []
    try:
        if getattr(spec.model.model, "confidence_head", None) is None: why.append("no confidence head")
        if spec.sample_idx_mapping.dtype not in (torch.int64, torch.int32): why.append("sample_idx_mapping dtype")
    except Exception as ex:
        why.append(repr(ex)[:120])
    return why


# ---------------------------------------------------------------------------------------------------------------- mask
def _zero_mask():
    if ST.dirty:
        ST.dead.zero_()
        ST.dirty = False
    ST.inv = None


def _launch_mask(ib, T, alpha, ctl, coff):
    nl = int(ib.logits_indices.shape[0])
    _mask_kernel[(1,)](ST.surv, ST.surv.stride(0), ib.expanded_idx_mapping, ib.expanded_local_pos, ib.logits_indices, ST.dead,
                       ST.inv8, ST.ctr, nl, int(T), float(alpha), int(ctl), int(coff), NSPEC=ST.nspec, BLOCK=MAXROWS, num_warps=4)
    ST.dirty = True
    return ST.inv8[:nl].view(torch.bool)


def _maskable(runner_ok, ib, desc):
    return (ST.enabled and runner_ok and ib is not None and int(ib.num_reqs) > 0 and int(ib.num_draft_tokens) > 0
            and int(ib.logits_indices.shape[0]) <= MAXROWS and int(desc.num_tokens) <= MAXROWS)


# 2026-11-28, DS41_PAD_DEAD=1: the graph-padding rows of a target FULL-graph replay (rows num_tokens .. desc.num_tokens,
# no request owns them) carry stale input ids and hidden states. Unmasked they route to essentially random experts; about a
# third of those are host-RAM experts outside the VRAM cache, so they land on the CPU pool and the GPU waits for them (9
# requests padded to a 12-request graph decoded slower than 12 real requests). Marking them dead sends their routes to the
# sentinel expert in the gated prep, exactly like the n216 dead draft rows. No real row is touched: outputs are unchanged.
PAD_DEAD = os.environ.get("DS41_PAD_DEAD", "0") == "1"


def _pad_dead(ib, desc):
    if not PAD_DEAD or not ST.enabled or ib is None or ST.dead is None:
        return
    T = int(desc.num_tokens); n = int(getattr(ib, "num_tokens", T))
    if 0 < n < T <= MAXROWS:
        ST.dead[n:T].fill_(1)
        ST.dirty = True


def _flush_block(blk):
    """Probe: one counter read per block (a host sync on the first step of a block, which is never timed)."""
    snap = ST.ctr.to("cpu").tolist()
    prev, ST.snap = ST.snap, snap
    host, ST.host = ST.host, {}
    if prev is None or blk < 0:
        return
    arm = CYCLE[blk % len(CYCLE)]
    d = [a - b for a, b in zip(snap, prev)]
    per_n = {}
    for a in ARMS:
        for n in range(9):
            c = ST.cell(a, n)
            if any(d[c:c + 5]):
                per_n[f"{a}|{n}"] = d[c:c + 5]
    _emit({"blk": blk, "arm": arm, "t": round(time.time(), 2), "cnt": per_n, "pairs": d[G_PAIRS], "ctlrows": d[G_CTL],
           "host": {str(n): [v[0], round(v[1], 4), round(v[2], 4)] for n, v in host.items()}, "msc": ST.msc})
    ST.msc = 0
    ST.ctl = os.path.exists(os.path.join(OUT, "ctl.on"))


def _row_stats(h, h0, inv, nl, li):
    """Shadow steps: rows whose final hidden state differs between the two replays, split by the real run's live / dead rows."""
    a = h[li].float(); b = h0[li].float()
    diff = (a != b).any(dim=1)
    dead = inv if inv is not None else torch.zeros(nl, dtype=torch.bool, device=h.device)
    live = ~dead
    num = (a - b).abs().amax(dim=1)
    den = b.abs().amax(dim=1).clamp_min(1e-20)
    rel = torch.where(live, num / den, torch.zeros_like(num)).amax()
    zero_live = (live & (a.abs().amax(dim=1) == 0)).sum()
    return torch.stack([(diff & live).sum().float(), (diff & dead).sum().float(), dead.sum().float(), rel.float(), zero_live.float()])


# ---------------------------------------------------------------------------------------------------------------- install
def install():
    if MODE not in ("probe", "forms"):
        return
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dfs
    from vllm.v1.worker.gpu.spec_decode.dspark import speculator as dss
    cls = dss.DSparkSpeculator
    if getattr(cls, "_n216_deferred", False):
        return
    cls._n216_deferred = True
    _ORIG["capture"] = dfs.DFlashSpeculator.capture       # the stock capture, before n219 wraps it
    orig_init = cls.__init__

    def init(self, *a, **kw):
        orig_init(self, *a, **kw)                          # n219's deferred install runs inside
        try:
            _alloc(self)
            _install_now()
        except Exception as ex:                            # never take the server down: the form stays off
            ST.enabled = False
            ST.why_off = repr(ex)[:300]
            _log(f"NOT installed: {ST.why_off}")
    cls.__init__ = init


def _install_now():
    if getattr(_install_now, "done", False):
        return
    _install_now.done = True
    from vllm.v1.worker.gpu import model_runner as mr
    from vllm.v1.worker.gpu import cudagraph_utils as cgu
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rsm
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dfs
    from vllm.v1.worker.gpu.spec_decode.dflash import cudagraph as dfc
    from vllm.v1.worker.gpu.spec_decode.dspark import speculator as dss
    from vllm.v1.worker.gpu.spec_decode.dspark import n219_hooks as H
    from vllm.v1.worker.gpu.spec_decode.dspark import n207_kernels as K207
    R = mr.GPUModelRunner
    if H.MODE != "forms" or "M" not in H.FORMS or "V" not in H.FORMS:
        ST.enabled = False
        ST.why_off = "needs DS41_N219=forms with V and M (the rider set)"
    if not ST.enabled:
        _log(f"DISABLED: {ST.why_off}")
        return

    # ---- drafter: third graph set 'msc' = ms + confidence head + survival store
    prev_ss = dss.DSparkSpeculator._sample_sequential

    def sample_sequential(self, num_reqs, head_hidden):
        if H._F4["capturing"] == "msc":
            H._sample_sequential_ms(self, num_reqs, head_hidden)
            _conf_store(self, num_reqs, head_hidden)
            return None
        return prev_ss(self, num_reqs, head_hidden)
    dss.DSparkSpeculator._sample_sequential = sample_sequential

    prev_cap = dfs.DFlashSpeculator.capture

    def capture(self):
        prev_cap(self)                                     # n219: stock + ms
        mgr = self.query_cudagraph_manager
        sets = getattr(mgr, "_n207_sets", None) if mgr is not None else None
        why = _msc_ok(self) if sets and "ms" in sets else ["no ms set"]
        if why:
            ST.enabled = False
            ST.why_off = "msc set not captured: " + ", ".join(why)
            _log(f"DISABLED: {ST.why_off}")
            return
        stock = mgr.graphs
        try:
            mgr.graphs = {}
            H._F4["capturing"] = "msc"
            try:
                _ORIG["capture"](self)
            finally:
                H._F4["capturing"] = None
            sets["msc"] = mgr.graphs
        except Exception as ex:
            sets.pop("msc", None)
            ST.enabled = False
            ST.why_off = f"msc capture failed: {ex!r}"[:300]
        mgr.graphs = stock
        if ST.enabled:
            _log(f"drafter graph set captured: msc {len(sets['msc'])} (ms {len(sets['ms'])}, stock {len(stock)})")
        else:
            _log(f"DISABLED: {ST.why_off}")
    dfs.DFlashSpeculator.capture = capture

    prev_dft = dfc.DFlashCudaGraphManager.run_fullgraph

    def dft_run(self, desc):
        st = ST.step
        sets = getattr(self, "_n207_sets", None)
        if (ST.enabled and st is not None and st["arm"] != "N" and H.ST.vp_step and sets and desc in sets.get("msc", {})
                and ST.cur_slots is not None):
            out = H._replay_set(self, desc, "msc")
            ST.fresh[ST.cur_slots] = True
            ST.msc += 1
            return out
        return prev_dft(self, desc)
    dfc.DFlashCudaGraphManager.run_fullgraph = dft_run

    # ---- target: gate the prep while the target FULL graphs are captured
    prev_tcap = cgu.ModelCudaGraphManager.capture

    def tgt_capture(self, *a, **kw):
        sc = _find_sc()
        if sc is None or not ST.enabled:
            return prev_tcap(self, *a, **kw)
        sc._N216["sites"] = 0
        sc._N216["on"] = True
        try:
            return prev_tcap(self, *a, **kw)
        finally:
            sc._N216["on"] = False
            _log(f"target graphs captured with the gated prep: {sc._N216['sites']} masked prep launches traced, "
                 f"{len(getattr(self, 'graphs', {}) or {})} graphs")
    cgu.ModelCudaGraphManager.capture = tgt_capture

    # ---- step bookkeeping
    prev_exec = R.execute_model

    def execute_model(self, scheduler_output, *a, **kw):
        dummy = bool(kw.get("dummy_run", False)) or (len(a) >= 2 and bool(a[1])) or bool(kw.get("is_profile", False))
        ST.live = not dummy
        ST.ib = None; ST.step = None; ST.cur_slots = None
        try:
            return prev_exec(self, scheduler_output, *a, **kw)
        finally:
            ST.live = False
    R.execute_model = execute_model

    prev_prep = R.prepare_inputs

    def prepare_inputs(self, *a, **kw):
        ib = prev_prep(self, *a, **kw)
        if ST.live and hasattr(ib, "idx_mapping_np") and int(ib.num_reqs) > 0:
            ST.ib = ib
            ST.cur_slots = np.array(ib.idx_mapping_np[: int(ib.num_reqs)], dtype=np.int64, copy=True)
            ST.was_fresh = bool(ST.fresh[ST.cur_slots].all())
            ST.fresh[ST.cur_slots] = False
            ST.runner_ok = (getattr(self, "batch_sharder", None) is None and getattr(self, "pcp_manager", None) is None
                            and getattr(self, "pp_handler", None) is None)
        return ib
    R.prepare_inputs = prepare_inputs

    prev_tgt = cgu.ModelCudaGraphManager.run_fullgraph

    def tgt_run(self, desc):
        ib, ST.ib = ST.ib, None
        if not _maskable(getattr(ST, "runner_ok", False), ib, desc):
            _zero_mask()
            if getattr(ST, "runner_ok", False):
                _pad_dead(ib, desc)
            return prev_tgt(self, desc)
        n = int(ib.num_reqs)
        T = int(desc.num_tokens)
        if not ST.warm:                                    # compile the mask kernel on the first real step (all-live write)
            ST.warm = True
            _launch_mask(ib, T, 0.0, 0, G_CTL)
            _zero_mask()
        if MODE == "forms":
            a = alpha_for("B", n)
            ST.step = {"arm": "B", "n": n}
            if a > 0.0 and ST.was_fresh:
                ST.inv = _launch_mask(ib, T, a, 0, ST.cell("B", n)); ST.inv_used = False
            else:
                _zero_mask()
            _pad_dead(ib, desc)                            # after the mask kernel, which rewrites dead[0:T]
            return prev_tgt(self, desc)
        # ---- probe
        ST.k += 1
        k = ST.k
        blk = k // BLOCK
        first = blk != ST.blk
        if first:
            _flush_block(ST.blk)
            ST.blk = blk
        arm = CYCLE[blk % len(CYCLE)]
        st = ST.step = {"arm": arm, "n": n, "k": k, "kind": None}
        now = time.perf_counter()
        p = ST.prev
        if p is not None and p[5] and p[0] == k - 1 and p[1] == blk and p[3] == n and arm != "SH":
            dt = (now - p[4]) * 1e3
            if dt < 250.0:
                h = ST.host.setdefault(n, [0, 0.0, 0.0])
                h[0] += 1; h[1] += dt; h[2] += dt * dt
        ST.prev = (k, blk, arm, n, now, (not first) and arm != "SH")
        if arm == "N":
            _zero_mask()
            return prev_tgt(self, desc)
        a = alpha_for(arm, n)
        if arm in ("B", "C"):
            if a > 0.0 and ST.was_fresh:
                ST.inv = _launch_mask(ib, T, a, 0, ST.cell(arm, n)); ST.inv_used = False
            else:
                _zero_mask()
            return prev_tgt(self, desc)
        # SH: double replay; the second (real) run is the one the server continues on
        if not ST.was_fresh or first:
            st["kind"] = "skip"
            _zero_mask()
            return prev_tgt(self, desc)
        kind = "ex" if a > 0.0 else "aa"
        if k % 4 == 3:
            kind = "aa"
        if ST.ctl and k % 4 == 1:
            kind = "ctl"
        st["kind"] = kind
        nl = int(ib.logits_indices.shape[0])
        if kind == "ctl":
            _launch_mask(ib, T, 0.0, 1, G_CTL)
        else:
            _zero_mask()
        out0 = prev_tgt(self, desc)
        h0 = (out0[0] if isinstance(out0, tuple) else out0).clone()
        inv = None
        if kind == "ex":
            ST.inv = _launch_mask(ib, T, a, 0, ST.cell("SH", n)); ST.inv_used = False
            inv = ST.inv.clone()
        else:
            ST.dirty = True
            _zero_mask()
        out = prev_tgt(self, desc)
        h = out[0] if isinstance(out, tuple) else out
        st["h0"] = h0
        st["inv"] = inv
        st["rows"] = _row_stats(h, h0, inv, nl, ib.logits_indices)
        return out
    cgu.ModelCudaGraphManager.run_fullgraph = tgt_run

    # ---- acceptance: the same invalid mask in both sampling paths
    prev_ga = K207.greedy_accept

    def greedy_accept(top, draft_sampled, cu_num_logits, num_reqs, num_speculative_steps):
        inv = ST.inv
        if inv is not None:
            assert inv.shape[0] == draft_sampled.shape[0], "n216: invalid mask does not match the logit rows"
            draft_sampled = draft_sampled.masked_fill(inv, -1)
            ST.inv_used = True
        return prev_ga(top, draft_sampled, cu_num_logits, num_reqs, num_speculative_steps)
    K207.greedy_accept = greedy_accept

    prev_rs = rsm.RejectionSampler.__call__

    def rs_call(self, logits, input_batch, draft_logits=None, invalid_drafts=None):
        inv = ST.inv
        if inv is not None:
            assert inv.shape[0] == logits.shape[0], "n216: invalid mask does not match the logit rows"
            invalid_drafts = inv if invalid_drafts is None else (invalid_drafts | inv)
            ST.inv_used = True
        return prev_rs(self, logits, input_batch, draft_logits, invalid_drafts)
    rsm.RejectionSampler.__call__ = rs_call

    prev_sample = R.sample

    def sample(self, hidden_states, input_batch, grammar_output):
        st = ST.step
        had = ST.inv is not None
        try:
            res = prev_sample(self, hidden_states, input_batch, grammar_output)
        finally:
            ST.inv = None
        if had and not ST.inv_used:
            raise RuntimeError("n216: a masked target step was sampled without the acceptance cap")
        if MODE != "probe" or st is None or "k" not in st:
            return res
        nr = int(input_batch.num_reqs)
        _tok_kernel[(1,)](res[1], ST.ctr, nr, ST.cell(st["arm"], st["n"]), BLOCK=64, num_warps=1)
        kind = st.get("kind")
        if kind in ("ex", "aa", "ctl"):
            rec = {"sh": kind, "k": st["k"], "n": st["n"], "t": round(time.time(), 2)}
            try:
                K = self.num_speculative_steps
                nl = int(input_batch.logits_indices.shape[0])
                rows = st["rows"].tolist()
                rec.update(live_diff=int(rows[0]), dead_diff=int(rows[1]), dead=int(rows[2]), live_rel=rows[3], live_zero=int(rows[4]))
                if H.ST.vp_step and nl == nr * (K + 1):
                    so0 = H._vp_sample(self, st["h0"], input_batch)          # unmasked run, no cap (ST.inv is None here)
                    ns0 = so0.num_sampled.to(torch.int64); ns = res[1].to(torch.int64)
                    inv = st["inv"]
                    cap = (K - inv.view(nr, K + 1).sum(dim=1)) if inv is not None else torch.full_like(ns, K)
                    exp = torch.minimum(ns0, cap + 1)
                    ar = torch.arange(K + 1, device=ns.device).view(1, -1)
                    pm = ar < torch.minimum(ns, exp).view(-1, 1)
                    ne_ns = (ns != exp).sum()
                    ne_id = ((res[0].sampled_token_ids[:nr] != so0.sampled_token_ids[:nr]) & pm).sum()
                    acct = ((ns + res[2].to(torch.int64)) != (K + 1)).sum()
                    capped = (ns0 > cap + 1).sum()
                    v = torch.stack([ne_ns, ne_id, acct, capped, ns.sum(), ns0.sum()]).tolist()
                    rec.update(ne_ns=v[0], ne_id=v[1], acct=v[2], capped=v[3], tok=v[4], tok0=v[5], reqs=nr)
                else:
                    rec["tok_skip"] = 1
            except Exception as ex:
                rec["err"] = repr(ex)[:200]
            st.pop("h0", None); st.pop("inv", None); st.pop("rows", None)
            _emit(rec)
        return res
    R.sample = sample
    _log(f"installed mode={MODE} alpha B {ALPHA['B']} C {ALPHA['C']} cycle {CYCLE} block {BLOCK} out {OUT if MODE == 'probe' else '-'}")
