"""Portions of this module derive from Mia's AI Lab, overlay/exl3.py in
GLM-5.3-Flash-EXL3-2x-DGX-Sparks, first published 2026-08-27, which precedes this
project. The routed-expert EXL3/MCG path, its pointer-table construction, expert-map
pinning and diagnostic strings originate there.

Copyright (c) 2026 Mia's AI Lab. MIT. See THIRD_PARTY_NOTICES.md.

The EXL3 trellis format, the MCG codebook and the quantization method are ExLlamaV3's
work, Copyright (c) 2025 Turboderp, MIT. See THIRD_PARTY_NOTICES.md.
"""

# SPDX-License-Identifier: Apache-2.0
# EXL3 trellis quantization for routed experts, dense linears
# (non_routed_exl3), lm_head (ParallelLMHead) and row-wise n-gram embedding
# tables (ngram_embedding).
#
# Codebooks are mcg or mul1. Per-tensor K comes from layer_bits and
# non_routed_exl3.layers; matrices are padded to multiples of 128.
# Non-routed tensors without a spec stay native (UnquantizedLinearMethod).
#
# Experts never expand to a persistent BF16 weight; LinearEXL3 /
# exllamav3_ext runs the trellis GEMM. TP=2 shards gate/up column-wise and
# down row-wise; the MoE runner all-reduces the combined output.

from __future__ import annotations

import importlib
import math
import os
from typing import TYPE_CHECKING, Any

import re
try:
    import torch
    import torch.nn.functional as F
    from torch.nn.parameter import Parameter
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    Parameter = None  # type: ignore[assignment]

try:
    from vllm.logger import init_logger
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
        FusedMoEMethodBase,
    )
    from vllm.model_executor.layers.linear import (
        LinearBase,
        LinearMethodBase,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
        QuantizeMethodBase,
    )
    from vllm.model_executor.layers.quantization import register_quantization_config
    from vllm.model_executor.utils import set_weight_attrs
    _VLLM_AVAILABLE = True
    # Under the "vllm." hierarchy so vLLM's logging config actually emits these
    # INFO lines; a bare module name is dropped and the load log shows nothing.
    logger = init_logger("vllm." + __name__)
except ImportError:
    import logging
    _VLLM_AVAILABLE = False
    logger = logging.getLogger("vllm." + __name__)

    class FusedMoEQuantConfig:  # type: ignore[no-redef]
        pass

    class FusedMoEMethodBase:  # type: ignore[no-redef]
        pass

    class LinearBase:  # type: ignore[no-redef]
        pass

    class LinearMethodBase:  # type: ignore[no-redef]
        pass

    class UnquantizedLinearMethod:  # type: ignore[no-redef]
        pass

    class QuantizationConfig:  # type: ignore[no-redef]
        pass

    class QuantizeMethodBase:  # type: ignore[no-redef]
        pass

    def register_quantization_config(name: str):  # type: ignore[no-redef]
        def decorator(cls):
            return cls
        return decorator

    def set_weight_attrs(param, attrs):  # type: ignore[no-redef]
        for k, v in attrs.items():
            setattr(param, k, v)

MCG_MULTIPLIER = 0xCBAC1FED
MCG_MARKER_SIGNED_INT32 = -877912083
MUL1_MULTIPLIER = 0x83DCD12D
MUL1_MARKER_SIGNED_INT32 = -2082680531
EXL3_SUFFIXES = ("trellis", "suh", "svh", "mcg", "mul1")
SWIGLU_LIMIT_DEFAULT = 10.0
TEMP_ROWS_FUSED = 2048
# host-expert overlap: run the cold (host-RAM) expert launch on a side stream, concurrent with the hot launch.
# Value = SMs given to the cold launch (multiple of 8; 0 = serial split launch). Needs XMOE_EXT=xmoe_flatns3d+.
_EXL3_OVERLAP_DECODE = int(os.environ.get("EXL3_HOST_OVERLAP_SMS", "0") or 0)
_EXL3_OVERLAP_PREFILL = int(os.environ.get("EXL3_HOST_OVERLAP_SMS_PREFILL", str(_EXL3_OVERLAP_DECODE)) or 0)
_EXL3_OVERLAP_GROUP = int(os.environ.get("EXL3_HOST_OVERLAP_GROUP", "0") or 0)   # SMs per cold expert group (0 = 8; needs 3e+)
_EXL3_SIDE_STREAMS: dict = {}
_EXL3_NO_FAT_SLICE = os.environ.get("EXL3_FAT_SLICE", "1") == "0"
# prefill DMA streaming (EXL3_HOST_DMA=1, 2026-09-29): in prefill every host-resident (cold) expert is needed, so instead of
# the cold kernel reading them over PCIe with SM loads (~22-25 GB/s), copy engines stream them into rotating VRAM staging slots
# (56 GB/s per GPU, both GPUs at once) in batches of _DMA_B experts, the cold kernel runs each batch from VRAM on the side stream,
# and the next MoE layer's first batches are prefetched while attention runs. Decode (CUDA graphs) keeps the UVA path.
_EXL3_HOST_DMA_MODE = int(os.environ.get("EXL3_HOST_DMA", "0") or 0)   # 1 = stream all cold experts, 2 = only the active ones
_EXL3_HOST_DMA = _EXL3_HOST_DMA_MODE > 0
_DMA_B = int(os.environ.get("EXL3_HOST_DMA_BATCH", "16"))
_DMA_NS = int(os.environ.get("EXL3_HOST_DMA_SLOTS", "3"))
_EXL3_DMA_COLD_FUSED = os.environ.get("EXL3_HOST_DMA_COLD_FUSED", "0") == "1"
_DMA_MIN_TOKENS = int(os.environ.get("EXL3_HOST_DMA_MIN_TOKENS", "65"))   # below this, cold experts stay zero-copy (UVA): a short
# chunk touches few rows per expert, so each cold weight crosses PCIe about once either way and the copy only adds latency
_DMA_HOT_FIRST = os.environ.get("EXL3_HOST_DMA_HOT_FIRST", "1") == "1"   # launch the hot experts before the cold batch loop
_DMA_SMS = int(os.environ.get("EXL3_HOST_DMA_SMS", "0") or 0)   # cold-side SM budget while DMA staging is on (0 = the prefill overlap value)
_DMA_STATE: dict = {}      # device index -> {"s13": [..], "s2": [..], "copy": Stream, "free": [Event|None]*NS, "shape": (r13, r2)}
_DMA_LAST_LAYER: dict = {}  # device index -> last registered DMA layer (links layer -> next layer for prefetch)


def _dma_register(layer, h13, h2, dev):
    """Load time: allocate the device's staging slots (once) and link this layer into the per-device prefetch chain."""
    r13 = tuple(h13.host.shape[1:]); r2 = tuple(h2.host.shape[1:])
    st = _DMA_STATE.get(dev.index)
    if st is None:
        st = _DMA_STATE[dev.index] = {
            "s13": [torch.empty((_DMA_B,) + r13, dtype=torch.int16, device=dev) for _ in range(_DMA_NS)],
            "s2": [torch.empty((_DMA_B,) + r2, dtype=torch.int16, device=dev) for _ in range(_DMA_NS)],
            "copy": None, "free": [None] * _DMA_NS, "shape": (r13, r2)}
        logger.info("EXL3 host DMA: %d staging slots x %d experts on %s (%.0f MB)", _DMA_NS, _DMA_B, dev,
                    _DMA_NS * _DMA_B * (h13.host[0].numel() + h2.host[0].numel()) * 2 / 1e6)
    if st["shape"] != (r13, r2):
        return False   # different per-layer K: this layer keeps the UVA path
    n_cold = len(h13.cold)
    layer._exl3_dma = {"h13": h13, "h2": h2, "n_cold": n_cold,
                       "batches": [(i, min(i + _DMA_B, n_cold)) for i in range(0, n_cold, _DMA_B)],
                       "ptr": None, "bmask": None, "pre": {}, "next": None}
    prev = _DMA_LAST_LAYER.get(dev.index)
    if prev is not None:
        prev._exl3_dma["next"] = layer
    _DMA_LAST_LAYER[dev.index] = layer
    return True


def _dma_tables(layer, dev, n_exp):
    """First prefill use: pointer tables with every cold expert redirected to its staging slot + per-batch expert masks."""
    D = layer._exl3_dma; st = _DMA_STATE[dev.index]
    if D["ptr"] is not None:
        return D
    cold = D["h13"].cold
    idx = torch.tensor(cold, dtype=torch.long, device=dev)
    g = []; u = []; d = []
    for i, e in enumerate(cold):
        j, r = divmod(i, _DMA_B); sl = j % _DMA_NS
        g.append(st["s13"][sl][r][0].data_ptr()); u.append(st["s13"][sl][r][1].data_ptr()); d.append(st["s2"][sl][r].data_ptr())
    ptrs = layer._exl3_ptrs
    D["ptr"] = {}
    for key, vals in (("gate_trellis", g), ("up_trellis", u), ("down_trellis", d)):
        t = ptrs[key].clone(); t[idx] = torch.tensor(vals, dtype=torch.int64, device=dev); D["ptr"][key] = t
    bm = []
    for (i0, i1) in D["batches"]:
        m = torch.zeros(n_exp + 1, dtype=torch.bool, device=dev); m[idx[i0:i1]] = True; bm.append(m)
    D["bmask"] = bm
    return D


def _dma2_prep(layer, dev):
    """Mode 2 (active-only): per-slot pointer tables for this layer (base = its hot/UVA tables; cold entries are rewritten per
    batch) and the device address vectors of each slot's rows."""
    D = layer._exl3_dma; st = _DMA_STATE[dev.index]
    if D.get("tabs") is not None:
        return D
    if st.get("addr") is None:
        st["addr"] = [{"gate_trellis": torch.tensor([st["s13"][sl][r][0].data_ptr() for r in range(_DMA_B)], dtype=torch.int64, device=dev),
                       "up_trellis": torch.tensor([st["s13"][sl][r][1].data_ptr() for r in range(_DMA_B)], dtype=torch.int64, device=dev),
                       "down_trellis": torch.tensor([st["s2"][sl][r].data_ptr() for r in range(_DMA_B)], dtype=torch.int64, device=dev)}
                      for sl in range(_DMA_NS)]
        st["rr"] = 0
    ptrs = layer._exl3_ptrs
    D["tabs"] = [{k: ptrs[k].clone() for k in ("gate_trellis", "up_trellis", "down_trellis")} for _ in range(_DMA_NS)]
    D["pos"] = {e: i for i, e in enumerate(D["h13"].cold)}
    return D


def _dma2_issue(layer, dev, sl, experts):
    """Copy each listed cold expert's rows (host row order) into slot `sl` rows 0..n-1, after that slot's last reader."""
    st = _DMA_STATE[dev.index]; D = layer._exl3_dma
    if st["copy"] is None:
        st["copy"] = torch.cuda.Stream(dev)
    cs = st["copy"]
    with torch.cuda.stream(cs):
        if st["free"][sl] is not None:
            cs.wait_event(st["free"][sl])
        for r, e in enumerate(experts):
            i = D["pos"][e]
            st["s13"][sl][r].copy_(D["h13"].host[i], non_blocking=True)
            st["s2"][sl][r].copy_(D["h2"].host[i], non_blocking=True)
        ev = torch.cuda.Event(); ev.record(cs)
    return ev


def _dma_issue(layer, j, dev):
    """Enqueue the host->VRAM copy of cold batch j of `layer` into slot j % NS (after that slot's last reader finished)."""
    st = _DMA_STATE[dev.index]; D = layer._exl3_dma
    if st["copy"] is None:
        st["copy"] = torch.cuda.Stream(dev)
    cs = st["copy"]; sl = j % _DMA_NS; i0, i1 = D["batches"][j]
    with torch.cuda.stream(cs):
        if st["free"][sl] is not None:
            cs.wait_event(st["free"][sl])
        st["s13"][sl][: i1 - i0].copy_(D["h13"].host[i0:i1], non_blocking=True)
        st["s2"][sl][: i1 - i0].copy_(D["h2"].host[i0:i1], non_blocking=True)
        ev = torch.cuda.Event(); ev.record(cs)
    return ev
# lean routing prep (decode-sized calls, tokens <= FAT_EXPERT_THRESHOLD): skip the fat-route ops that cannot fire,
# reuse expert_count as standard_count, one fewer where/neg pair for the split counts, and constant ones / token-index
# tensors from fixed buffers allocated once outside graph capture (never regrown, so captured graphs stay valid).
_EXL3_LEAN_PREP = os.environ.get("EXL3_LEAN_PREP", "0") == "1"
_LEAN_MAX_ROWS = 4096
_LEAN_BUFS: dict = {}


def _lean_const(kind: str, device: torch.device, topk: int = 0):
    key = (kind, str(device), topk)
    buf = _LEAN_BUFS.get(key)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # never allocate constants inside a capture: kernels there only run on replay
        if kind == "ones":
            buf = torch.ones(_LEAN_MAX_ROWS, dtype=torch.long, device=device)
        else:
            buf = torch.arange(_LEAN_MAX_ROWS, dtype=torch.long, device=device) // topk
        _LEAN_BUFS[key] = buf
    return buf
try:
    FAT_EXPERT_THRESHOLD = max(0, int(os.environ.get("VLLM_EXL3_FAT_THRESHOLD", "256")))
except (TypeError, ValueError):
    FAT_EXPERT_THRESHOLD = 256
MOE_ACT_SILU = 0
# Shared fused scratch: decode is sequential across layers.
_FUSED_TEMP_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

# The schedule is deliberately expressed as inclusive ranges.  Keeping the
# policy here (rather than in a serving script) lets vLLM callers use the same
# batch-adaptive behaviour regardless of how the plugin is loaded.
DEFAULT_SPECULATIVE_SCHEDULE: list[tuple[int, int, int]] = [
    (1, 4, 3),
    (5, 8, 2),
    (9, 16, 1),
]
SPECULATIVE_SCHEDULE_ENV = "VLLM_EXL3_SPEC_SCHEDULE"
ADAPTIVE_VERIFICATION_ENV = "VLLM_EXL3_ADAPTIVE_VERIFICATION"


def compute_mla_kv_cache_bytes(
    context_len: int,
    num_layers: int = 43,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    dtype_bytes: int = 1,
) -> int:
    """Return the FP8 MLA KV-cache footprint for ``context_len`` tokens.

    DeepSeek-V4 stores one compressed KV latent and one decoupled RoPE key per
    layer.  The calculation is intentionally integer-only so callers can use
    it for an exact allocation or admission decision before starting a boot.
    """
    values = {
        "context_len": context_len,
        "num_layers": num_layers,
        "kv_lora_rank": kv_lora_rank,
        "qk_rope_head_dim": qk_rope_head_dim,
        "dtype_bytes": dtype_bytes,
    }
    normalized: dict[str, int] = {}
    for name, value in values.items():
        if isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")
        try:
            integer = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError(f"{name} must be an integer") from exc
        if integer != value:
            raise ValueError(f"{name} must be an integer")
        if integer < 0:
            raise ValueError(f"{name} must be non-negative")
        normalized[name] = integer

    return (
        normalized["context_len"]
        * normalized["num_layers"]
        * (normalized["kv_lora_rank"] + normalized["qk_rope_head_dim"])
        * normalized["dtype_bytes"]
    )


def _env_float_override(default: float, *names: str, minimum: float | None = None) -> float:
    """Read the first valid finite float from a list of environment names."""
    for name in names:
        raw = os.environ.get(name)
        if raw is None:
            continue
        try:
            value = float(raw.strip())
        except (AttributeError, TypeError, ValueError):
            continue
        if not math.isfinite(value) or (minimum is not None and value < minimum):
            continue
        return value
    return default


def _env_int_override(default: int, *names: str, minimum: int | None = None) -> int:
    """Read the first valid integer from a list of environment names."""
    for name in names:
        raw = os.environ.get(name)
        if raw is None:
            continue
        try:
            value = int(raw.strip(), 10)
        except (AttributeError, TypeError, ValueError):
            continue
        if minimum is not None and value < minimum:
            continue
        return value
    return default


def validate_context_scaling(
    max_model_len: int,
    model_weights_gb: float = 95.4,
    total_mem_gb: float = 128.0,
    mem_util: float = 0.90,
    chunk_size: int = 2048,
) -> dict[str, float | int | bool]:
    """Validate an MLA context ceiling against a unified-memory budget.

    ``VLLM_EXL3_CONTEXT_*`` variables are the canonical overrides.  Shorter
    ``VLLM_EXL3_*`` aliases are accepted for shell compatibility.  Invalid
    values are ignored and leave the corresponding function argument intact.
    ``chunk_size`` is reported so callers can associate the result with their
    chunked-prefill configuration; it does not alter the static KV footprint.
    """
    if isinstance(max_model_len, bool) or not isinstance(max_model_len, int):
        raise ValueError("max_model_len must be a positive integer")
    if max_model_len <= 0:
        raise ValueError("max_model_len must be positive")

    model_weights_gb = _env_float_override(
        float(model_weights_gb),
        "VLLM_EXL3_CONTEXT_MODEL_WEIGHTS_GB",
        "VLLM_EXL3_MODEL_WEIGHTS_GB",
    )
    total_mem_gb = _env_float_override(
        float(total_mem_gb),
        "VLLM_EXL3_CONTEXT_TOTAL_MEM_GB",
        "VLLM_EXL3_TOTAL_MEM_GB",
    )
    mem_util = _env_float_override(
        float(mem_util),
        "VLLM_EXL3_CONTEXT_MEM_UTIL",
        "VLLM_EXL3_MEM_UTIL",
    )
    chunk_size = _env_int_override(
        int(chunk_size),
        "VLLM_EXL3_CONTEXT_CHUNK_SIZE",
        "VLLM_EXL3_CHUNK_SIZE",
        minimum=1,
    )

    if not math.isfinite(model_weights_gb) or model_weights_gb < 0:
        raise ValueError("model_weights_gb must be finite and non-negative")
    if not math.isfinite(total_mem_gb) or total_mem_gb <= 0:
        raise ValueError("total_mem_gb must be finite and positive")
    if not math.isfinite(mem_util) or not 0.0 < mem_util <= 1.0:
        raise ValueError("mem_util must be finite and in (0.0, 1.0]")

    kv_cache_bytes = compute_mla_kv_cache_bytes(max_model_len)
    kv_cache_gb = kv_cache_bytes / (1024**3)
    usable_mem_gb = total_mem_gb * mem_util
    available_headroom_gb = usable_mem_gb - model_weights_gb - kv_cache_gb
    safety_margin_gb = total_mem_gb - model_weights_gb - kv_cache_gb
    return {
        "max_model_len": max_model_len,
        "kv_cache_bytes": kv_cache_bytes,
        "kv_cache_gb": kv_cache_gb,
        "usable_mem_gb": usable_mem_gb,
        "available_headroom_gb": available_headroom_gb,
        "fits": available_headroom_gb > 0.0,
        "safety_margin_gb": safety_margin_gb,
        "chunk_size": chunk_size,
    }


def _validated_speculative_schedule(schedule: object) -> list[tuple[int, int, int]] | None:
    """Return a normalized schedule, or ``None`` when it is invalid.

    A schedule with overlapping ranges is ambiguous, so it is rejected rather
    than silently depending on item order.  Gaps are valid and intentionally
    return zero draft tokens for the uncovered batch sizes.
    """
    if not isinstance(schedule, (list, tuple)) or not schedule:
        return None

    normalized: list[tuple[int, int, int]] = []
    for entry in schedule:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            return None
        values: list[int] = []
        for value in entry:
            # Do not silently truncate floats (or accept booleans, which are
            # ``int`` subclasses) in a serving policy supplied by a caller.
            if isinstance(value, bool):
                return None
            if isinstance(value, int):
                values.append(value)
                continue
            if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
                values.append(int(value.strip(), 10))
                continue
            return None
        min_bs, max_bs, draft_tokens = values
        if min_bs < 1 or max_bs < min_bs or draft_tokens < 0:
            return None
        normalized.append((min_bs, max_bs, draft_tokens))

    normalized.sort(key=lambda item: (item[0], item[1], item[2]))
    for previous, current in zip(normalized, normalized[1:]):
        if current[0] <= previous[1]:
            return None
    return normalized


def parse_speculative_schedule(schedule_str: str) -> list[tuple[int, int, int]]:
    """Parse ``min_batch:max_batch:draft_tokens`` schedule entries.

    Invalid, empty, or ambiguous values safely fall back to a fresh copy of
    :data:`DEFAULT_SPECULATIVE_SCHEDULE`.  Returning a copy prevents a caller
    from mutating the process-wide default policy accidentally.
    """
    if not isinstance(schedule_str, str) or not schedule_str.strip():
        return list(DEFAULT_SPECULATIVE_SCHEDULE)

    entries: list[list[int]] = []
    try:
        for raw_entry in schedule_str.split(","):
            fields = [field.strip() for field in raw_entry.split(":")]
            if len(fields) != 3 or any(not field for field in fields):
                raise ValueError("each schedule entry must contain three integers")
            entries.append([int(field, 10) for field in fields])
    except (TypeError, ValueError, OverflowError):
        return list(DEFAULT_SPECULATIVE_SCHEDULE)

    normalized = _validated_speculative_schedule(entries)
    return normalized if normalized is not None else list(DEFAULT_SPECULATIVE_SCHEDULE)


def get_speculative_draft_tokens(
    batch_size: int,
    schedule: list | None = None,
) -> int:
    """Return the draft-token count for a scheduler batch size.

    ``schedule`` overrides :envvar:`VLLM_EXL3_SPEC_SCHEDULE`.  When neither is
    supplied, the default policy is 3/2/1 draft tokens for batches 1--4,
    5--8, and 9--16 respectively; all other batch sizes return zero.
    """
    try:
        batch_size = int(batch_size)
    except (TypeError, ValueError, OverflowError):
        return 0
    if batch_size <= 0:
        return 0

    if schedule is None:
        configured = os.environ.get(SPECULATIVE_SCHEDULE_ENV)
        active_schedule = (
            parse_speculative_schedule(configured)
            if configured is not None
            else list(DEFAULT_SPECULATIVE_SCHEDULE)
        )
    elif isinstance(schedule, str):
        active_schedule = parse_speculative_schedule(schedule)
    else:
        active_schedule = _validated_speculative_schedule(schedule)
        if active_schedule is None:
            active_schedule = list(DEFAULT_SPECULATIVE_SCHEDULE)

    for min_bs, max_bs, draft_tokens in active_schedule:
        if min_bs <= batch_size <= max_bs:
            return draft_tokens
    return 0


def is_adaptive_verification_enabled() -> bool:
    """Return whether confidence-based speculative verification is enabled.

    Only explicit affirmative values enable the feature.  This fail-closed
    policy keeps an unset, misspelled, or otherwise unknown environment value
    from changing verification behaviour unexpectedly in a serving process.
    """
    value = os.environ.get(ADAPTIVE_VERIFICATION_ENV, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def filter_speculative_candidates(
    probs: torch.Tensor,
    threshold: float = 0.5,
    *,
    return_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | int]:
    """Keep the confident prefix of each speculative candidate sequence.

    Candidate verification is sequential: once a candidate falls below
    ``threshold``, that candidate and every later candidate in the same
    sequence are pruned.  A one-dimensional input is treated as one sequence
    and returns a Python ``int`` count; batched inputs return one ``long``
    count per leading sequence. ``return_tensor=True`` keeps a one-dimensional
    result's count as a scalar tensor instead of synchronizing to a Python int.
    """
    if isinstance(threshold, bool):
        raise ValueError("threshold must be finite and in [0.0, 1.0]")
    try:
        threshold = float(threshold)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("threshold must be finite and in [0.0, 1.0]") from exc
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be finite and in [0.0, 1.0]")

    if not isinstance(probs, torch.Tensor):
        raise TypeError(f"probs must be a torch.Tensor, got {type(probs).__name__}")

    if probs.ndim == 0:
        raise ValueError("probs must have a candidate dimension (at least 1D)")

    num_candidates = probs.shape[-1]
    if num_candidates == 0:
        mask = torch.zeros_like(probs, dtype=torch.bool)
        if probs.ndim == 1:
            count = torch.zeros((), dtype=torch.long, device=probs.device)
            return mask, count if return_tensor else 0
        return mask, torch.zeros(probs.shape[:-1], dtype=torch.long, device=probs.device)

    confident = torch.ge(probs, threshold)
    # cumprod encodes the first-failure cutoff without Python loops or host
    # synchronization, so the operation remains on the candidate tensor's
    # device during decode.
    mask = torch.cumprod(confident.to(dtype=torch.int64), dim=-1).to(dtype=torch.bool)
    kept_counts = mask.sum(dim=-1, dtype=torch.long)
    if probs.ndim == 1:
        return mask, kept_counts if return_tensor else int(kept_counts.item())
    return mask, kept_counts


def _narrow_tp(tensor: torch.Tensor, dim: int, tp_rank: int, tp_size: int) -> torch.Tensor:
    if tp_size <= 1:
        return tensor
    size = int(tensor.shape[dim])
    if size % tp_size:
        raise ValueError(
            f"EXL3 TP shard: dim {dim} size {size} is not divisible by tp={tp_size}"
        )
    chunk = size // tp_size
    return tensor.narrow(dim, chunk * tp_rank, chunk).contiguous()


def _resolve_tp_geometry(*owners: Any) -> tuple[int, int]:
    """Resolve per-layer TP metadata before consulting process-wide TP state."""
    for owner in owners:
        if owner is None:
            continue
        rank = getattr(owner, "tp_rank", None)
        size = getattr(owner, "moe_tp_size", None)
        if size is None:
            size = getattr(owner, "tp_size", None)
        if size is None:
            size = getattr(owner, "_exl3_tp_size", None)
        if rank is not None or size is not None:
            return int(rank) if rank is not None else 0, int(size) if size is not None else 1

    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    return get_tensor_model_parallel_rank(), get_tensor_model_parallel_world_size()


def shard_exl3_col(loaded: torch.Tensor, suffix: str, tp_rank: int, tp_size: int) -> torch.Tensor:
    """Gate/up: trellis dim 1 and svh dim 0 are column-parallel."""
    if suffix == "trellis":
        return _narrow_tp(loaded, 1, tp_rank, tp_size)
    if suffix == "svh":
        return _narrow_tp(loaded, 0, tp_rank, tp_size)
    return loaded.contiguous()


def shard_exl3_row(loaded: torch.Tensor, suffix: str, tp_rank: int, tp_size: int) -> torch.Tensor:
    """Down: trellis dim 0 and suh dim 0 are row-parallel."""
    if suffix == "trellis":
        return _narrow_tp(loaded, 0, tp_rank, tp_size)
    if suffix == "suh":
        return _narrow_tp(loaded, 0, tp_rank, tp_size)
    return loaded.contiguous()


def _install_exllamav3_namespace() -> None:
    """Validate that the native ExLlamaV3 package and extension are importable."""
    import exllamav3_ext  # noqa: F401  — compiled extension must exist

    # ExLlamaV3 1.4+ imports cleanly as a regular package and its LinearEXL3
    # constructor relies on the real NullConfig/InferParams implementation.
    # Namespace stubs used by much older builds hide those classes and fail only
    # after a full checkpoint load, so deliberately exercise the normal import.
    importlib.import_module("exllamav3.modules.quant.exl3")


def load_linear_exl3_cls():
    _install_exllamav3_namespace()
    return importlib.import_module("exllamav3.modules.quant.exl3").LinearEXL3


def make_linear_exl3(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    mcg: torch.Tensor | None = None,
    mul1: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
):
    """Build a LinearEXL3 over already-sharded packed tensors. No BF16 expand."""
    if out_dtype is None and torch is not None:
        out_dtype = torch.float16
    cls = load_linear_exl3_cls()
    return cls(
        config=None,
        in_features=int(suh.numel()),
        out_features=int(svh.numel()),
        trellis=trellis.contiguous(),
        suh=suh.contiguous(),
        svh=svh.contiguous(),
        mcg=mcg.contiguous() if mcg is not None else None,
        mul1=mul1.contiguous() if mul1 is not None else None,
        out_dtype=out_dtype,
        transformers_fix=True,
    )


def execute_exl3_linear(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    mcg: torch.Tensor | None = None,
    mul1: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Real EXL3 expert GEMM entry (LinearEXL3 / exllamav3_ext)."""
    if out_dtype is None and torch is not None:
        out_dtype = torch.float32
    inner = make_linear_exl3(
        trellis, suh, svh, mcg, mul1,
        out_dtype=torch.float16 if torch is not None else None,
    )
    return inner.forward(x.contiguous().half(), {}, out_dtype=out_dtype)


def fused_moe_enabled() -> bool:
    return os.environ.get("EXL3_FUSED_MOE", "1") != "0"


def load_exllamav3_ext():
    import exllamav3_ext

    return exllamav3_ext


def _load_native_exl3_ext():
    """Return the optional native extension, without making it a hard dependency."""
    try:
        module = importlib.import_module("vllm_exl3_c")
    except Exception:
        return None
    return module if callable(getattr(module, "p2b_fused_moe", None)) else None


def native_moe_kernel_available() -> bool:
    """Whether the compiled cooperative native MoE entry point is available."""
    return _load_native_exl3_ext() is not None


def _exllamav3_moe_available() -> bool:
    try:
        return callable(getattr(load_exllamav3_ext(), "exl3_moe", None))
    except Exception:
        return False


def get_moe_kernel_backend() -> str:
    """Resolve ``VLLM_EXL3_MOE_KERNEL`` to the requested/available backend.

    ``native`` and ``exllamav3`` are intentionally returned as requested even
    when their optional extension is absent.  The dispatch function then applies
    the documented graceful fallback; this makes configuration introspection
    deterministic and avoids importing CUDA extensions during config parsing.
    """
    requested = os.environ.get("VLLM_EXL3_MOE_KERNEL", "auto").strip().lower()
    if requested not in {"native", "exllamav3", "auto"}:
        logger.warning(
            "Unknown VLLM_EXL3_MOE_KERNEL=%r; using auto selection", requested
        )
        requested = "auto"
    if requested != "auto":
        return requested
    if native_moe_kernel_available():
        return "native"
    if _exllamav3_moe_available():
        return "exllamav3"
    return "loop"


def _exl3_moe_accepts_num_active(fn) -> bool:
    try:
        import inspect

        if "num_active" in inspect.signature(fn).parameters:
            return True
    except (TypeError, ValueError):
        pass
    doc = getattr(fn, "__doc__", None) or ""
    return "num_active" in doc or "arg29" in doc or doc.count("arg") >= 30


def pin_exl3_expert_map(
    layer: torch.nn.Module, device: torch.device
) -> torch.Tensor | None:
    """Move expert_map onto `device` once. CUDA graph capture forbids a CPU→GPU copy."""
    emap = getattr(layer, "expert_map", None)
    if emap is None:
        return None
    raw_id = id(emap)
    cached = getattr(layer, "_exl3_pinned_expert_map", None)
    if (
        getattr(layer, "_exl3_raw_expert_map_id", None) == raw_id
        and cached is not None
        and cached.device == device
        and cached.dtype == torch.long
    ):
        return cached
    pinned = emap.to(device=device, dtype=torch.long)
    layer._exl3_pinned_expert_map = pinned
    layer._exl3_raw_expert_map_id = raw_id
    return pinned


_DS41_PAD_DEAD = os.environ.get("DS41_PAD_DEAD", "0") == "1"


def _ds41_n216_dead(tokens, dev):
    """2026-11-28: the n216 dead-row flags (sitecustomize._N216) while target graphs are captured with the gated prep,
    as a bool [tokens] tensor; None otherwise (eager prefill, drafter graphs, n216 off). Used for calls the fused prep does
    not take (more than 64 tokens), so graph-padding rows never reach the expert kernels or the CPU pool."""
    import sys as _sys_ds41
    sc = _sys_ds41.modules.get("sitecustomize")
    st = getattr(sc, "_N216", None) if sc is not None else None
    if not st or not st.get("on") or st.get("dead") is None:
        return None
    dn = st["dead"]
    if tokens > dn.numel() or dn.device != dev:
        return None
    return dn[:tokens] != 0


def map_topk_to_local(
    ids: torch.Tensor,
    n_local: int,
    expert_map: torch.Tensor | None,
) -> torch.Tensor:
    """ids (T, K) global expert ids → local ids, invalid/non-local → n_local sentinel.

    `expert_map` must already live on `ids.device` (see pin_exl3_expert_map).
    """
    flat = ids.reshape(-1)
    if expert_map is None:
        invalid = (flat < 0) | (flat >= n_local)
        return torch.where(invalid, flat.new_full(flat.shape, n_local), flat)
    if expert_map.device != flat.device or expert_map.dtype != torch.long:
        raise RuntimeError(
            "EXL3 expert_map is not pinned to the hidden-state device; "
            "call pin_exl3_expert_map before fused apply (CUDA graphs forbid the copy)"
        )
    n_global = int(expert_map.numel())
    safe = flat.clamp(min=0, max=max(n_global - 1, 0))
    mapped = expert_map[safe] if n_global else flat.new_full(flat.shape, n_local)
    invalid = (flat < 0) | (flat >= n_global) | (mapped < 0) | (mapped >= n_local)
    return torch.where(invalid, flat.new_full(flat.shape, n_local), mapped)


def apply_exl3_python_loop(
    x2d: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    inners: list[dict[str, Any]],
    expert_map: torch.Tensor | None,
    limit: float | None = None,
    *,
    only_experts: set[int] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unique-expert LinearEXL3 loop. `only_experts` is local ids (fat-expert fallback)."""
    tokens, hidden = x2d.shape
    if out is None:
        out = torch.zeros(tokens, hidden, dtype=torch.float32, device=x2d.device)
    unique = torch.unique(ids)
    for raw in unique.tolist():
        e_raw = int(raw)
        if e_raw < 0:
            continue
        e = e_raw
        if expert_map is not None:
            mapped = int(expert_map[e].item()) if expert_map.numel() > e else e
            if mapped < 0:
                continue
            e = mapped
        if e >= len(inners):
            continue
        if only_experts is not None and e not in only_experts:
            continue
        token_idx, k_pos = (ids == int(raw)).nonzero(as_tuple=True)
        h = x2d.index_select(0, token_idx)
        pack = inners[e]
        gate = pack["gate"].forward(h.contiguous().half(), {}, out_dtype=torch.float32)
        up = pack["up"].forward(h.contiguous().half(), {}, out_dtype=torch.float32)
        if limit is not None and limit > 0:
            gate = gate.clamp(max=limit)
            up = up.clamp(min=-limit, max=limit)
        act = F.silu(gate) * up
        down = pack["down"].forward(act.contiguous().half(), {}, out_dtype=torch.float32)
        scale = weights[token_idx, k_pos].unsqueeze(-1).to(dtype=torch.float32)
        out.index_add_(0, token_idx, down * scale)
    return out


def build_exl3_fused_state(layer: torch.nn.Module, inners: list[dict[str, Any]]) -> None:
    """Pointer tables + fused temps, once after load. No per-token alloc."""
    try:
        exllamav3_ext = load_exllamav3_ext()
    except Exception:
        exllamav3_ext = None

    device = layer.w13_trellis.device
    n_exp = len(inners)
    # Gate/up input rotations are immutable after load. Cache this compatibility
    # fact once so fat-prefill dispatch never calls torch.equal on CUDA tensors
    # in the per-expert hot loop.
    for pack in inners:
        pack["_exl3_gate_up_shared_suh"] = bool(
            torch.equal(pack["gate"].suh, pack["up"].suh)
        )
    hidden = int(layer._exl3_hidden_size)
    intermediate = int(layer._exl3_intermediate_local)

    def _ptrs(which: str, attr: str) -> torch.Tensor:
        return torch.tensor(
            [int(getattr(pack[which], attr).data_ptr()) for pack in inners],
            dtype=torch.int64,
            device=device,
        )

    layer._exl3_ptrs = {
        "gate_trellis": _ptrs("gate", "trellis"),
        "gate_suh": _ptrs("gate", "suh"),
        "gate_svh": _ptrs("gate", "svh"),
        "up_trellis": _ptrs("up", "trellis"),
        "up_suh": _ptrs("up", "suh"),
        "up_svh": _ptrs("up", "svh"),
        "down_trellis": _ptrs("down", "trellis"),
        "down_suh": _ptrs("down", "suh"),
        "down_svh": _ptrs("down", "svh"),
    }
    # Short aliases match the native extension terminology and keep the table
    # ABI stable for callers that construct their own RoutedExperts wrapper.
    layer._exl3_ptrs.update(
        {
            "gate_t_ptrs": layer._exl3_ptrs["gate_trellis"],
            "gate_suh_ptrs": layer._exl3_ptrs["gate_suh"],
            "gate_svh_ptrs": layer._exl3_ptrs["gate_svh"],
            "up_t_ptrs": layer._exl3_ptrs["up_trellis"],
            "up_suh_ptrs": layer._exl3_ptrs["up_suh"],
            "up_svh_ptrs": layer._exl3_ptrs["up_svh"],
            "down_t_ptrs": layer._exl3_ptrs["down_trellis"],
            "down_suh_ptrs": layer._exl3_ptrs["down_suh"],
            "down_svh_ptrs": layer._exl3_ptrs["down_svh"],
        }
    )
    idx = int(device.index) if device.index is not None else 0
    if exllamav3_ext is not None and hasattr(
        exllamav3_ext, "exl3_moe_max_concurrency"
    ):
        concurrency = int(exllamav3_ext.exl3_moe_max_concurrency(idx))
        if concurrency < 1:
            concurrency = 1
    else:
        # Native p2b does not consume ExLlamaV3 scratch buffers.
        layer._exl3_fused_temps = None
        layer._exl3_fused_concurrency = 0
        layer._exl3_k = int(layer._exl3_bits)
        return
    key = (str(device), hidden, intermediate, concurrency)
    temps = _FUSED_TEMP_CACHE.get(key)
    if temps is None:
        temps = (
            torch.empty((concurrency, TEMP_ROWS_FUSED, hidden), dtype=torch.float16, device=device),
            torch.empty((concurrency, TEMP_ROWS_FUSED, hidden), dtype=torch.float16, device=device),
            torch.empty((concurrency, TEMP_ROWS_FUSED, intermediate), dtype=torch.float16, device=device),
            torch.empty((concurrency, TEMP_ROWS_FUSED, intermediate), dtype=torch.float16, device=device),
        )
        _FUSED_TEMP_CACHE[key] = temps
    layer._exl3_fused_temps = temps
    layer._exl3_fused_concurrency = concurrency
    layer._exl3_k = int(layer._exl3_bits)


def _native_moe_dimensions_supported(
    x2d: torch.Tensor,
    layer: torch.nn.Module,
    inners: list[dict[str, Any]],
    limit: float | None = None,
) -> bool:
    """Supported decode geometry; extension ABI support is checked separately."""
    if x2d.dim() != 2 or not x2d.is_cuda:
        return False
    if limit is not None and (not math.isfinite(limit) or limit < 0):
        return False
    hidden_meta = int(getattr(layer, "_exl3_hidden_size", x2d.shape[1]))
    inter_meta = int(getattr(layer, "_exl3_intermediate_local", 2048))
    rows = int(x2d.shape[0])
    bits = int(getattr(layer, "_exl3_k", getattr(layer, "_exl3_bits", -1)))
    if not (
        rows >= 1
        and int(x2d.shape[1]) == hidden_meta == 4096
        and inter_meta in (1024, 2048)
        and bits in (2, 3, 4)
        and len(inners) > 0
    ):
        return False
    return rows <= _native_moe_max_rows(bits)


# Measured on one GB10 (sm_121) against exllamav3 exl3_moe in the same process, identical
# experts and routing, 288 experts, top-8, hidden 4096, intermediate 2048. Speedup of
# p2b_fused_moe over exl3_moe, median of 50 launches with fresh routing per launch:
#
#   K=2:  m=1 1.69x   m=2 1.21x   m=4 1.23x   m=8 1.06x
#   K=3:  m=1 1.27x   m=2 0.95x   m=4 0.96x   m=8 0.82x
#   K=4:  m=1 1.28x   m=2 1.00x   m=4 1.01x   m=8 0.89x
#
# The native ABI takes one row per launch, so cost grows linearly with rows while exl3_moe
# batches them in a single launch. Those measurements predate the current native kernels,
# so the per-bit cap is opt-in (VLLM_EXL3_NATIVE_MOE_MEASURED_CAP=1) and the default keeps
# the dispatch contract of up to 8 decode rows. Receipt: tools/receipts/ab_moe_gb10.json.
_NATIVE_MOE_MAX_ROWS = {2: 8, 3: 1, 4: 1}
_NATIVE_MOE_CONTRACT_ROWS = 8


def _native_moe_max_rows(bits: int) -> int:
    """Decode row cap for native dispatch: env override, measured cap when opted in, else 8."""
    override = os.environ.get("VLLM_EXL3_NATIVE_MOE_MAX_ROWS")
    if override:
        try:
            value = int(override)
        except ValueError:
            logger.warning(
                "Ignoring non-integer VLLM_EXL3_NATIVE_MOE_MAX_ROWS=%r", override
            )
        else:
            return max(0, value)
    if os.environ.get("VLLM_EXL3_NATIVE_MOE_MEASURED_CAP", "0") == "1":
        return _NATIVE_MOE_MAX_ROWS.get(int(bits), _NATIVE_MOE_CONTRACT_ROWS)
    return _NATIVE_MOE_CONTRACT_ROWS


def _apply_native_fused_moe(
    x2d: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    layer: torch.nn.Module,
    inners: list[dict[str, Any]],
    expert_map: torch.Tensor | None,
    limit: float | None = None,
) -> torch.Tensor | None:
    """Run the native cooperative kernel for decode rows when it is safe.

    The native ABI consumes one input row and one routing list per launch.  A
    decode batch is therefore submitted as row views into one preallocated
    output tensor.  No per-token pointer/weight tensors are allocated; the only
    conversion is one contiguous int32 routing table for the complete batch.
    Invalid/non-local IDs are clamped to a valid pointer and receive zero
    routing weight, preventing an out-of-bounds read while preserving fallback
    semantics.
    """
    module = _load_native_exl3_ext()
    if module is None or not _native_moe_dimensions_supported(
        x2d, layer, inners, limit
    ):
        return None
    intermediate = int(getattr(layer, "_exl3_intermediate_local", 2048))
    clamp_limit = float(limit) if limit is not None else 0.0
    extended_abi = getattr(module, "P2B_MOE_ABI_VERSION", 1) >= 2
    if not extended_abi and (intermediate != 2048 or clamp_limit > 0):
        # A stale .so still accepts the legacy arguments but would interpret TP2
        # pointer tables as 2048-wide weights or silently omit required clipping.
        reason = "local intermediate width/clipping requires native MoE ABI 2; rebuild vllm_exl3_c"
        layer._exl3_native_error = reason
        getattr(logger, "warning_once", logger.warning)(
            "Native EXL3 MoE fallback: %s (intermediate=%s, limit=%s)",
            reason, intermediate, clamp_limit,
        )
        return None
    ptrs = getattr(layer, "_exl3_ptrs", None)
    if not isinstance(ptrs, dict):
        return None
    required = (
        "gate_trellis",
        "gate_suh",
        "gate_svh",
        "up_trellis",
        "up_suh",
        "up_svh",
        "down_trellis",
        "down_suh",
        "down_svh",
    )
    if any(key not in ptrs for key in required):
        return None

    n_exp = len(inners)
    local = map_topk_to_local(ids, n_exp, expert_map).reshape(ids.shape)
    topk = int(local.shape[-1])
    if topk < 1:
        return None
    # p2b_fused_moe reads int32 IDs and fp16 routing weights.  Clamp before
    # conversion so the invalid sentinel cannot wrap into a large int32 value.
    safe_ids = local.clamp(min=0, max=n_exp - 1).to(dtype=torch.int32).contiguous()
    valid = (local >= 0) & (local < n_exp)
    safe_weights = (
        weights.reshape_as(local)
        .to(dtype=torch.float16)
        .mul(valid.to(dtype=torch.float16))
        .contiguous()
    )
    xh = x2d.to(dtype=torch.float16).contiguous()
    native_out = torch.empty_like(xh)
    k = int(getattr(layer, "_exl3_k", getattr(layer, "_exl3_bits", 4)))
    fn = module.p2b_fused_moe
    extra_args = (intermediate, clamp_limit) if extended_abi else ()
    for row in range(int(x2d.shape[0])):
        result = fn(
            xh[row : row + 1],
            native_out[row : row + 1],
            ptrs["gate_trellis"],
            ptrs["gate_suh"],
            ptrs["gate_svh"],
            ptrs["up_trellis"],
            ptrs["up_suh"],
            ptrs["up_svh"],
            ptrs["down_trellis"],
            ptrs["down_suh"],
            ptrs["down_svh"],
            safe_ids[row],
            safe_weights[row],
            k,
            k,
            k,
            True,
            *extra_args,
        )
        # pybind returns the same output tensor, while lightweight test doubles
        # may return a fresh tensor.  Accommodate both without synchronizing.
        if isinstance(result, torch.Tensor) and result is not native_out:
            native_out[row : row + 1].copy_(result.reshape(1, -1))
    return native_out.to(dtype=torch.float32)


_FAT_SCRATCH_CACHE: dict[tuple[str, int, int, int, int], dict[str, torch.Tensor]] = {}
_FAT_SCRATCH_SHARED = os.environ.get("EXL3_FAT_SCRATCH_SHARED", "1") == "1"


def _fat_scratch(
    device: torch.device, capacity: int, gate: Any
) -> dict[str, torch.Tensor]:
    hidden = int(getattr(gate, "in_features", 4096))
    intermediate = int(getattr(gate, "out_features", 2048))
    k_words = int(gate.trellis.shape[2])
    bucketed_cap = max(256, ((int(capacity) + 255) // 256) * 256)
    if _FAT_SCRATCH_SHARED:
        # (2026-09-29) ONE grow-only scratch per device/shape instead of one per 256-row bucket. Every row-dependent
        # buffer is used as [:n_rows] (a contiguous row slice), so the largest set serves all smaller experts. The per-bucket
        # cache never freed: up to 16 sets (~3.3 GB/GPU) at 4K-token chunks and 32 (~11 GB) at 8K, which OOM'd MAX_BATCHED=8192.
        key = (str(device), -1, intermediate, hidden, k_words)
        scratch = _FAT_SCRATCH_CACHE.get(key)
        if scratch is not None and scratch["h"].shape[0] >= bucketed_cap:
            return scratch
        if scratch is not None:
            del _FAT_SCRATCH_CACHE[key]; scratch = None   # grow: drop the smaller set first (stream-ordered reuse)
    else:
        key = (str(device), bucketed_cap, intermediate, hidden, k_words)
        scratch = _FAT_SCRATCH_CACHE.get(key)
        if scratch is not None:
            return scratch

    in_tiles, out_tiles, k_words = map(int, gate.trellis.shape)
    scratch = {
        "packed13": torch.empty(
            (in_tiles, 2 * out_tiles, k_words),
            dtype=torch.int16,
            device=device,
        ),
        "svh13": torch.empty(
            2 * intermediate, dtype=torch.float16, device=device
        ),
        "w13": torch.empty(
            (hidden, 2 * intermediate), dtype=torch.float16, device=device
        ),
        "w2": torch.empty(
            (intermediate, hidden), dtype=torch.float16, device=device
        ),
        "h": torch.empty(
            (bucketed_cap, hidden), dtype=torch.float16, device=device
        ),
        "h13": torch.empty(
            (bucketed_cap, hidden), dtype=torch.float16, device=device
        ),
        "gate_up": torch.empty(
            (bucketed_cap, 2 * intermediate), dtype=torch.float32, device=device
        ),
        "act": torch.empty(
            (bucketed_cap, intermediate), dtype=torch.float32, device=device
        ),
        "act_h": torch.empty(
            (bucketed_cap, intermediate), dtype=torch.float16, device=device
        ),
        "h2": torch.empty(
            (bucketed_cap, intermediate), dtype=torch.float16, device=device
        ),
        "down": torch.empty(
            (bucketed_cap, hidden), dtype=torch.float32, device=device
        ),
        "w_gate": torch.empty(
            (hidden, intermediate), dtype=torch.float16, device=device
        ),
        "w_up": torch.empty(
            (hidden, intermediate), dtype=torch.float16, device=device
        ),
        # Contiguous per-projection outputs for the distinct-suh branch: the
        # extension GEMM and Hadamard kernels index row-major contiguous
        # operands, so column slices of ``gate_up`` must not be handed to them.
        "g_tmp": torch.empty(
            (bucketed_cap, intermediate), dtype=torch.float32, device=device
        ),
        "u_tmp": torch.empty(
            (bucketed_cap, intermediate), dtype=torch.float32, device=device
        ),
    }
    _FAT_SCRATCH_CACHE[key] = scratch
    return scratch


def _fat_kernel_available() -> bool:
    native_c = _load_native_exl3_ext()
    return bool(native_c and hasattr(native_c, "exl3_fat_gemm"))


def apply_exl3_batched_fat(
    xh: torch.Tensor,
    token_sorted: torch.Tensor,
    weight_sorted: torch.Tensor,
    counts_host: list[int],
    inners: list[dict[str, Any]],
    limit: float | None,
    cap: int,
    out: torch.Tensor,
    use_kernel: bool = True,
    skip: set | None = None,
) -> torch.Tensor:
    """Run fat experts with persistent scratch and accelerated 128x128 CUDA GEMM.
    `skip`: expert ids handled elsewhere (busy cold experts run fused from the DMA staging) -- rows are stepped over."""
    native_c = _load_native_exl3_ext()
    ext = load_exllamav3_ext()
    offset = 0
    for e, n_rows in enumerate(counts_host):
        start = offset
        offset += n_rows
        if n_rows <= cap or (skip is not None and e in skip):
            continue

        token_idx = token_sorted[start:offset]
        gate = inners[e]["gate"]
        up = inners[e]["up"]
        down = inners[e]["down"]
        scratch = _fat_scratch(xh.device, n_rows, gate)
        intermediate = int(gate.out_features)

        h = scratch["h"][:n_rows]
        h13 = scratch["h13"][:n_rows]
        torch.index_select(xh, 0, token_idx, out=h)
        shared_suh = inners[e].get("_exl3_gate_up_shared_suh")
        if shared_suh is None:
            # Compatibility fallback for callers that bypass build_exl3_fused_state.
            shared_suh = bool(torch.equal(gate.suh, up.suh))
            inners[e]["_exl3_gate_up_shared_suh"] = shared_suh
        distinct_suh = not shared_suh
        if not distinct_suh:
            ext.had_r_128(h, h13, gate.suh, None, 1.0)

        packed13 = scratch["packed13"]
        out_tiles = int(gate.trellis.shape[1])
        if not (distinct_suh and _N92_SKIP_DEAD[0]): packed13[:, :out_tiles].copy_(gate.trellis)  # n92: only the shared-suh branch reads packed13
        if not (distinct_suh and _N92_SKIP_DEAD[0]): packed13[:, out_tiles:].copy_(up.trellis)
        gate_up = scratch["gate_up"][:n_rows]
        svh13 = scratch["svh13"]
        if not (distinct_suh and _N92_SKIP_DEAD[0]): svh13[:intermediate].copy_(gate.svh)  # n92: and svh13
        if not (distinct_suh and _N92_SKIP_DEAD[0]): svh13[intermediate:].copy_(up.svh)

        k = int(getattr(gate, "K", 4))
        mcg = bool(getattr(gate, "mcg", True))
        mul1 = bool(getattr(gate, "mul1", False))

        if (
            not distinct_suh
            and use_kernel
            and k == 4
            and mcg
            and not mul1
            and native_c is not None
            and hasattr(native_c, "exl3_fat_gemm")
        ):
            native_c.exl3_fat_gemm(
                h13, packed13, gate_up, svh13, k, mcg, mul1
            )
        else:
            if distinct_suh:
                gate_h = h13
                up_h = h
                ext.had_r_128(h, gate_h, gate.suh, None, 1.0)
                ext.had_r_128(up_h, up_h, up.suh, None, 1.0)
                w_gate = scratch["w_gate"]
                w_up = scratch["w_up"]
                ext.reconstruct(w_gate, gate.trellis, k, mcg, mul1); _N108[0] & 2048 and ext.reconstruct(w_gate, gate.trellis, k, mcg, mul1)  # n108 NOSUBMIT twin
                ext.reconstruct(w_up, up.trellis, k, mcg, mul1); _N108[0] & 2048 and ext.reconstruct(w_up, up.trellis, k, mcg, mul1)
                # Contiguous temporaries: ext.hgemm / ext.had_r_128 read and
                # write row-major contiguous matrices, and a column slice of
                # ``gate_up`` is neither (see patch_fat_distinct).
                g_tmp = scratch["g_tmp"][:n_rows]
                u_tmp = scratch["u_tmp"][:n_rows]
                ext.hgemm(gate_h, w_gate, g_tmp)
                ext.hgemm(up_h, w_up, u_tmp)
                ext.had_r_128(g_tmp, g_tmp, None, gate.svh, 1.0)
                ext.had_r_128(u_tmp, u_tmp, None, up.svh, 1.0)
            else:
                w13 = scratch["w13"]
                ext.reconstruct(w13, packed13, k, mcg, mul1)
                ext.hgemm(h13, w13, gate_up)
                ext.had_r_128(gate_up, gate_up, None, svh13, 1.0)

        if distinct_suh:
            gate_out = scratch["g_tmp"][:n_rows]
            up_out = scratch["u_tmp"][:n_rows]
        else:
            gate_out = gate_up[:, :intermediate]
            up_out = gate_up[:, intermediate:]
        if limit is not None and limit > 0:
            gate_out.clamp_(max=limit)
            up_out.clamp_(min=-limit, max=limit)
        act = scratch["act"][:n_rows]
        torch.sigmoid(gate_out, out=act)
        act.mul_(gate_out).mul_(up_out)
        act_h = scratch["act_h"][:n_rows]
        act_h.copy_(act)

        h2 = scratch["h2"][:n_rows]
        ext.had_r_128(act_h, h2, down.suh, None, 1.0)
        if (
            not distinct_suh
            and use_kernel
            and k == 4
            and mcg
            and not mul1
            and native_c is not None
            and hasattr(native_c, "exl3_fat_gemm_scatter")
        ):
            native_c.exl3_fat_gemm_scatter(
                h2,
                down.trellis,
                out,
                down.svh,
                token_idx,
                weight_sorted[start:offset],
                k,
                mcg,
                mul1,
            )
        else:
            w2 = scratch["w2"]
            ext.reconstruct(w2, down.trellis, k, mcg, mul1); _N108[0] & 2048 and ext.reconstruct(w2, down.trellis, k, mcg, mul1)
            down_out = scratch["down"][:n_rows]
            ext.hgemm(h2, w2, down_out)
            ext.had_r_128(down_out, down_out, None, down.svh, 1.0)
            down_out.mul_(weight_sorted[start:offset].unsqueeze(-1))
            out.index_add_(0, token_idx, down_out)
    return out


# decode-once prefill MoE (2026-10-01, DS4.1 lever 2): EXL3_DO=1 sends every VRAM-resident (hot) expert of an eager call with
# >= EXL3_DO_MIN_TOKENS tokens through kernels/xmoe_do (grouped GEMM that decodes each trellis tile once per <=128 rows instead of
# once per 32, + batched hadamard/act/scatter kernels; 1.3-1.8x per expert vs the fused kernel, also beats the fat path).
# Host-resident (cold) experts keep the side-stream fused launch / fat path. Scratch = the fused temps' hot groups (no new VRAM).
_EXL3_DO = os.environ.get("EXL3_DO", "0") == "1"
_DO_MIN = int(os.environ.get("EXL3_DO_MIN_TOKENS", "257"))
# Beam round 5 (2026-10-18): EXL3_DO_FP8=1 -> the decode-once module's do_moe8 (e4m3 GEMM operands: activations per
# row x 128 segment scale, decoded weights unscaled; kernels/do8) when the module has it (EXL3_DO_MOD=xmoe_do8).
_DO_FP8 = os.environ.get("EXL3_DO_FP8", "0") == "1"
_DO_INT8 = os.environ.get("EXL3_DO_INT8", "0") == "1"   # s8 operands (fixed codebook scale): ~3x lower GEMM error than e4m3, same speed
# EXL3_DO_COLD=1: host-resident experts too (same launches; their jobs interleaved with the hot ones so PCIe streaming overlaps
# compute); then no side-stream launch and no fat path. Only when the cold copies have the hot bit width.
_DO_COLD = os.environ.get("EXL3_DO_COLD", "0") == "1"
# EXL3_DO_COLD_FAT=<rows>: with decode-once on, host-resident experts above this many rows take the fat path (default: the fat
# threshold); above it they otherwise stay on the side-stream fused launch, overlapped with the hot decode-once work.
_DO_COLD_FAT = min(int(os.environ.get("EXL3_DO_COLD_FAT", "0") or 0), 2048)   # fused scratch holds <= TEMP_ROWS_FUSED rows/expert
_DO_STATE: dict = {}


def _do_ext():
    m = _DO_STATE.get("mod")
    if m is None:
        import sys as _sys
        import importlib as _il
        _name = os.environ.get("EXL3_DO_MOD", "xmoe_do")   # kernels/build/<name>: xmoe_do, xmoe_do_rs2, ...
        _sys.path.insert(0, os.environ.get("EXL3_DO_DIR", f"/opt/recipe/kernels/build/{_name}"))
        m = _il.import_module(_name)
        _DO_STATE["mod"] = m
        logger.info("EXL3 decode-once prefill MoE ACTIVE (min tokens %d): %s" % (_DO_MIN, m.__file__))
    return m


def _do_layer_cfg(layer):
    """(bits, cb, hot expert ids ascending) for a layer the decode-once kernel supports, else None. Cached per layer."""
    cfg = getattr(layer, "_exl3_do_cfg", 0)
    if cfg != 0:
        return cfg
    cfg = None
    fl = getattr(layer, "_exl3_codebook_flags", None)
    bits = int(getattr(layer, "_exl3_k", 0))
    if fl is not None and fl[0::2] == (fl[0],) * 3 and fl[1::2] == (fl[1],) * 3:
        cb = 1 if fl[0] else (2 if fl[1] else 0)
        if (bits, cb) in ((3, 2), (3, 1), (2, 1)) and int(layer._exl3_hidden_size) % 128 == 0 and int(layer._exl3_intermediate_local) % 128 == 0:
            cm = getattr(layer, "_exl3_cold_mask", None)
            n = int(layer._exl3_ptrs["gate_trellis"].shape[0])
            cold_list = [] if cm is None else [e for e, c in enumerate(cm[:n].tolist()) if c]
            do_all = cm is None or (_DO_COLD and int(getattr(layer, "_exl3_cold_k", bits)) == bits)
            hot = list(range(n)) if do_all else [e for e in range(n) if e not in set(cold_list)]
            hm = torch.ones(n, dtype=torch.bool, device=layer._exl3_ptrs["gate_trellis"].device)
            if not do_all:
                hm = ~cm[:n]
            cfg = (bits, cb, hot, hm, set(hot), do_all, set(cold_list))
            logger.info("EXL3 decode-once layer %s: bits %d cb %d, %d experts via decode-once (%d host-resident%s)"
                        % (getattr(layer, "layer_name", "?"), bits, cb, len(hot), len(cold_list), ", included" if do_all and cold_list else ""))
    layer._exl3_do_cfg = cfg
    return cfg


def _apply_do(layer, cfg, xh, out, local, do_route, flat_token, flat_weight, counts_host, scratch, limit):
    bits, cb, hot = cfg[0], cfg[1], cfg[2]
    cold = cfg[6] if cfg[5] else None
    n_exp = len(counts_host)
    R = sum(counts_host[e] for e in hot)
    if R == 0:
        return
    order = local.masked_fill(~do_route, n_exp).argsort()[:R]
    tok = flat_token[order]
    wts = flat_weight[order]
    rexp = local[order].int()
    cap = int(scratch[0].shape[0])
    jobs, off = [], 0
    for e in hot:
        c = counts_host[e]
        for s0 in range(0, c, 128):
            jobs.append((off + s0, min(128, c - s0), e))
        off += c
    p = layer._exl3_ptrs
    ext = _do_ext()
    dev = xh.device
    i = 0
    while i < len(jobs):
        rs = jobs[i][0]; j = i
        while j < len(jobs) and jobs[j][0] + jobs[j][1] - rs <= cap:
            j += 1
        re_ = jobs[j - 1][0] + jobs[j - 1][1]
        bj = jobs[i:j]
        if cold:
            cj = [x for x in bj if x[2] in cold]; hj = [x for x in bj if x[2] not in cold]
            if cj and hj:   # spread the PCIe-bound cold jobs evenly over the grid order
                bj = [None] * (len(cj) + len(hj)); step = len(bj) / len(cj); ci = 0
                for q in range(len(cj)): bj[int(q * step)] = cj[q]
                it = iter(hj); bj = [x if x is not None else next(it) for x in bj]
        jt = torch.tensor([(a - rs, b, e) for a, b, e in bj], dtype=torch.long).t().contiguous().pin_memory().to(dev, non_blocking=True)
        ((getattr(ext, "do_moe8i", None) if _DO_INT8 else getattr(ext, "do_moe8", None) if _DO_FP8 else None) or ext.do_moe)(xh, out, tok[rs:re_], wts[rs:re_], rexp[rs:re_], jt[0].int(), jt[1].int(), jt[2].contiguous(),
                   p["gate_trellis"], p["gate_suh"], p["gate_svh"], p["up_trellis"], p["up_suh"], p["up_svh"],
                   p["down_trellis"], p["down_suh"], p["down_svh"], *scratch, bits, cb,
                   float(limit) if (limit is not None and limit > 0) else 0.0, MOE_ACT_SILU)
        i = j


def apply_exl3_fused_moe(
    x2d: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    layer: torch.nn.Module,
    inners: list[dict[str, Any]],
    expert_map: torch.Tensor | None,
    limit: float | None = None,
) -> torch.Tensor:
    """One exl3_moe launch per layer. Experts with count > 128 fall back to LinearEXL3."""
    tokens, hidden = x2d.shape
    n_exp = len(inners)

    # Keep this entry point independently usable by callers that bypass
    # ``apply_exl3_experts`` (for example, custom vLLM runners).
    if get_moe_kernel_backend() == "native":
        try:
            native_out = _apply_native_fused_moe(
                x2d, ids, weights, layer, inners, expert_map, limit
            )
        except Exception as exc:
            native_out = None
            layer._exl3_native_error = repr(exc)
            logger.warning_once(
                "Native EXL3 MoE dispatch failed in fused entry point; "
                "falling back to ExLlamaV3/Python: %s",
                exc,
            )
        if native_out is not None:
            layer._exl3_last_apply = "native"
            return native_out

    try:
        import exllamav3_ext
    except Exception:
        # Direct callers may use this helper without installing ExLlamaV3.
        # Keep the same graceful fallback contract as ``apply_exl3_experts``.
        return apply_exl3_python_loop(
            x2d, ids if ids.dtype == torch.long else ids.long(), weights, inners, expert_map, limit
        )

    ptrs = getattr(layer, "_exl3_ptrs", None)
    temps = getattr(layer, "_exl3_fused_temps", None)
    if not ptrs or temps is None:
        raise RuntimeError("EXL3 fused pointer tables were not built after weight load")

    fp_cold = fp_hot = None
    fp = None
    fp_io = None
    _fat_done = False   # integrate-pf: EXL3_FAT_BEFORE_JOIN ran the fat path already
    _ch_do = None       # integrate-pf: host expert counts of the decode-once call (reused by the fat-before-join test)
    if _EXL3_FUSED_PREP and expert_map is None and 0 < tokens <= min(64, FAT_EXPERT_THRESHOLD):
        _cmp = getattr(layer, "_exl3_cold_mask_dec", None)
        if _cmp is None:
            _cmp = getattr(layer, "_exl3_cold_mask", None)
        if _EXL3_PREP_IO and x2d.is_contiguous():
            fp_io = _ds41_fused_prep2(ids, weights, n_exp, _cmp, x2d)
            fp = fp_io[:5] if fp_io is not None else None
        if fp is None:
            fp = _ds41_fused_prep(ids, weights, n_exp, _cmp)
    if fp is not None:
        expert_count, token_sorted, weight_sorted, fp_cold, fp_hot = fp
        standard_count = expert_count
        counts = expert_count[:n_exp]
        if fp_io is not None:
            out, xh = fp_io[5], fp_io[6]
        else:
            out = torch.zeros(tokens, hidden, dtype=torch.float32, device=x2d.device)
            xh = x2d.contiguous().half()
        fat = None; fat_possible = False; lean = False; do_on = False; do_cfg = None; do_route = None; dma_on = False; dma_cold_fused = False
        counts_host_dma = None; local = None; flat_token = None; flat_weight = None
    else:
        if ids.dtype != torch.long:
            ids = ids.long()
        local = map_topk_to_local(ids, n_exp, expert_map)
        topk = int(ids.shape[-1])
        if _DS41_PAD_DEAD:   # 2026-11-28: n216 dead rows (graph padding, skipped drafts) -> sentinel on this path too
            _dn = _ds41_n216_dead(tokens, x2d.device)
            if _dn is not None:
                local = torch.where(_dn.repeat_interleave(topk), local.new_full((), n_exp), local)
        lean = _EXL3_LEAN_PREP and 0 < tokens <= min(_DO_MIN - 1, FAT_EXPERT_THRESHOLD) and tokens * topk <= _LEAN_MAX_ROWS
        ones_c = _lean_const("ones", x2d.device) if lean else None
        tok_c = _lean_const("tok", x2d.device, topk) if lean else None
        lean = lean and ones_c is not None and tok_c is not None
        if lean:
            flat_token = tok_c[: tokens * topk]
        else:
            flat_token = torch.arange(tokens, device=x2d.device, dtype=torch.long).repeat_interleave(topk)
        flat_weight = weights.reshape(-1).to(dtype=torch.float16)
        # scatter_add stays on GPU. torch.bincount can host-stage and break CUDA graphs.
        expert_count = torch.zeros(n_exp + 1, dtype=torch.long, device=local.device)
        expert_count.scatter_add_(
            0, local.long(),
            ones_c[: local.numel()] if lean else torch.ones(local.shape, dtype=torch.long, device=local.device)
        )
        out, xh = _n108_stock(x2d) if _N108[0] else (torch.zeros(tokens, hidden, dtype=torch.float32, device=x2d.device), None)  # n108: ZL defers both past the routing sync
        xh = x2d.contiguous().half() if xh is None and out is not None else xh

        counts = expert_count[:n_exp]

        # with fat routing at a threshold below TEMP_ROWS_FUSED, every expert that could overflow the fused kernel's
        # rows is already routed to the fat path below, so slicing only re-streams host-resident cold experts and re-
        # reconstructs fat experts once per slice. EXL3_FAT_SLICE=0 skips it (A/B knob; default keeps upstream behavior).
        slice_ok = not (_EXL3_NO_FAT_SLICE and 0 < FAT_EXPERT_THRESHOLD < TEMP_ROWS_FUSED)
        if slice_ok and tokens > TEMP_ROWS_FUSED and bool((counts > TEMP_ROWS_FUSED).any().item()):
            logger.info_once("EXL3 fat-chunk slicing ACTIVE (tokens=%d)" % tokens)
            # Deep-context prefill chunks can route more than TEMP_ROWS_FUSED rows
            # to a single expert. The fused kernel covers at most TEMP_ROWS_FUSED
            # rows per expert, and the old fallback reconstructed whole experts
            # per chunk, stalling prefill by orders of magnitude past ~160k
            # context (the ">163k hang"). Within a slice of <= TEMP_ROWS_FUSED
            # tokens no expert can exceed TEMP_ROWS_FUSED rows (each token adds at
            # most one row per expert), so re-run the fused path per slice.
            # Prefill-only: decode batches are at most the largest capture size,
            # far below TEMP_ROWS_FUSED, and never reach this host sync.
            for s in range(0, tokens, TEMP_ROWS_FUSED):
                e = min(s + TEMP_ROWS_FUSED, tokens)
                out[s:e] = apply_exl3_fused_moe(
                    x2d[s:e], ids[s:e], weights[s:e], layer, inners, expert_map, limit
                )
            return out

        # counts[e] cannot exceed the row count, so with no more rows than the
        # threshold no expert can be fat. Testing that Python-side first keeps the
        # device sync below off the decode path, where graph capture forbids it.
        fat_possible = tokens > FAT_EXPERT_THRESHOLD
        do_cfg = _do_layer_cfg(layer) if (_EXL3_DO and tokens >= _DO_MIN and not lean and getattr(layer, "_exl3_ptrs", None)) else None
        do_on = do_cfg is not None and not torch.cuda.is_current_stream_capturing()
        if _CPU_PF and _CPU_RT is not None and tokens >= _CPU_PF_MIN_TOKENS and getattr(layer, "_exl3_cold_mask", None) is not None:
            _pf_out = _cpu_pf_moe(layer, x2d, xh, out, local, flat_token, flat_weight, counts, do_cfg, do_on, temps, ptrs, limit)
            if _pf_out is not None:
                return _pf_out   # EXL3_CPU_EXPERTS_PREFILL=1 (integrate-pf): host experts on the CPU pool
        do_route = None; out, xh = (out, xh) if out is not None else _n108_mk(x2d)  # n108: ZL fallback (CPU prefill declined or not taken)
        dma_on = False
        dma_cold_fused = False
        counts_host_dma = None
        if lean:
            # no fat routes possible: standard == all routes, standard_count == expert_count (bit-identical results)
            fat = None
            order = local.argsort()
            token_sorted = flat_token[order]
            weight_sorted = flat_weight[order]
            standard_count = expert_count
        else:
            fat = counts > FAT_EXPERT_THRESHOLD
            _cm0 = getattr(layer, "_exl3_cold_mask", None)
            dma_on = (_EXL3_HOST_DMA and tokens >= _DMA_MIN_TOKENS and tokens > 64 and _cm0 is not None and getattr(layer, "_exl3_dma", None) is not None
                      and not torch.cuda.is_current_stream_capturing())
            counts_host_dma = None
            if dma_on:
                counts_host_dma = counts.tolist()
                dma_on = max((counts_host_dma[e] for e in layer._exl3_dma["h13"].cold), default=0) <= TEMP_ROWS_FUSED
            if dma_on and _EXL3_DMA_COLD_FUSED:
                # busy cold experts (>FAT rows) run fused from the DMA staging instead of the fat path's UVA reconstruct.
                # (2026-09-29: the first version double-counted them -- apply_exl3_batched_fat picks experts by row count, not by
                # the fat mask -- KL 0.149 vs 0.053; they are now skipped there explicitly.)
                fat = fat & ~_cm0[:n_exp]
                dma_cold_fused = True
            if do_on and dma_on and do_cfg[5]:
                do_on = False   # cold experts are staged by the DMA path: never route them through decode-once directly
            fat_route = torch.zeros_like(local, dtype=torch.bool)
            if do_on:
                # hot experts -> decode-once (all of them, fat or not); cold fat experts stay on the fat path
                safe_local = local.clamp(min=0, max=max(n_exp - 1, 0))
                fat = (counts > _DO_COLD_FAT) & ~do_cfg[3] if _DO_COLD_FAT > 0 else fat & ~do_cfg[3]
                do_route = (local < n_exp) & do_cfg[3].index_select(0, safe_local)
                fat_route = do_route | ((local < n_exp) & fat.index_select(0, safe_local))
            elif fat_possible and bool(fat.any().item()):
                safe_local = local.clamp(min=0, max=max(n_exp - 1, 0))
                fat_route = (local < n_exp) & fat.index_select(0, safe_local)

            # The standard kernel handles non-fat routes. Fat routes are represented by
            # the invalid sentinel with zero weight here and are dispatched exactly once
            # below through the fat GEMM path.
            standard_local = local.masked_fill(fat_route, n_exp)
            standard_weight = flat_weight.masked_fill(fat_route, 0)
            order = standard_local.argsort()
            token_sorted = flat_token[order]
            weight_sorted = standard_weight[order]
            standard_count = torch.zeros(
                n_exp + 1, dtype=torch.long, device=local.device
            )
            standard_count.scatter_add_(
                0,
                standard_local.long(),
                torch.ones(standard_local.shape, dtype=torch.long, device=local.device),
            )
    if not dma_on and getattr(layer, "_exl3_dma", None) is not None and layer._exl3_dma.get("pre"):
        layer._exl3_dma["pre"] = {}   # prefetched slots are only valid for the DMA path of this same forward
    fn = exllamav3_ext.exl3_moe
    # -1 = unknown active count: max-concurrency grid, no .item() host sync.
    n_active_host = -1 if _exl3_moe_accepts_num_active(fn) else None

    k = int(getattr(layer, "_exl3_k", 4))
    args = (
        xh,
        out,
        standard_count,
        token_sorted,
        weight_sorted,
        temps[0],
        temps[1],
        temps[2],
        temps[3],
        MOE_ACT_SILU,
        k,
        k,
        k,
        ptrs["gate_trellis"],
        ptrs["gate_suh"],
        ptrs["gate_svh"],
        ptrs["up_trellis"],
        ptrs["up_suh"],
        ptrs["up_svh"],
        ptrs["down_trellis"],
        ptrs["down_suh"],
        ptrs["down_svh"],
        *getattr(layer, "_exl3_codebook_flags", (True, False, True, False, True, False)),
        float(limit) if (limit is not None and limit > 0) else 0.0,
    )
    cold_mask = getattr(layer, "_exl3_cold_mask", None)
    force = getattr(exllamav3_ext, "xmoe_set_force_group", None)
    if do_on and do_cfg[5]:
        _apply_do(layer, do_cfg, xh, out, local, do_route, flat_token, flat_weight, counts.tolist(),
                  [t.view(-1, t.shape[-1]) for t in temps], limit)
    elif (_CPU_RT is not None and cold_mask is not None and 0 < tokens <= _CPU_MAX_T and not dma_on
          and getattr(layer, "_exl3_cpu_slot", None) is not None
          and _cpu_split_launch(layer, x2d, xh, out, standard_count, token_sorted, weight_sorted, fp_cold, fp_hot,
                                args, fn, n_active_host, limit)):
        pass   # EXL3_CPU_EXPERTS=1: host-resident cold experts on the CPU pool, hot experts launched inside _cpu_split_launch
    elif cold_mask is not None and force is not None and os.environ.get("EXL3_HOST_SPLIT", "1") == "1":
        # split launch: hot experts on the (flat) decode kernel, host-resident cold experts on the group kernel,
        # which streams each expert contiguously over PCIe. Negative counts = skip but keep the row offsets.
        # Both launches atomically accumulate into `out`.
        if fp_cold is not None:
            cold_count, hot_count = fp_cold, fp_hot
        else:
            cold_count = torch.where(cold_mask, standard_count, -standard_count)
            hot_count = -cold_count if lean else torch.where(cold_mask, -standard_count, standard_count)
        la = list(args)
        ck = int(getattr(layer, "_exl3_cold_k", k))
        ovl = _EXL3_OVERLAP_PREFILL if tokens > 64 else _EXL3_OVERLAP_DECODE
        if dma_on and _DMA_SMS > 0:
            ovl = _DMA_SMS   # staged cold experts read VRAM, not PCIe: their share of the SMs can follow their share of the rows
        conc = int(temps[0].shape[0]); g_cold = ovl // 8
        budget = getattr(exllamav3_ext, "xmoe_set_sm_budget", None)
        slot = getattr(exllamav3_ext, "xmoe_set_lock_slot", None)
        if 0 < g_cold < conc and budget is not None and slot is not None:
            # Overlap: cold launch on a side stream (own lock buffer, own temp groups, `ovl` SMs), hot launch on the
            # current stream with the remaining SMs, so both grids are co-resident (their group/grid barriers spin).
            # Graph-capturable: the fork/join is event based. `out` is accumulated atomically by both.
            dev = x2d.device
            nsm = _EXL3_SIDE_STREAMS.get(("nsm", dev))
            if nsm is None:
                nsm = _EXL3_SIDE_STREAMS[("nsm", dev)] = torch.cuda.get_device_properties(dev).multi_processor_count
            side = _EXL3_SIDE_STREAMS.get(dev)
            if side is None:
                side = _EXL3_SIDE_STREAMS[dev] = torch.cuda.Stream(dev)
            g_hot = conc - g_cold
            logger.info_once("EXL3 host-expert overlap ACTIVE (cold launch on a side stream: decode %d SMs, prefill %d SMs of %d)"
                             % (_EXL3_OVERLAP_DECODE, _EXL3_OVERLAP_PREFILL, nsm))
            main = torch.cuda.current_stream(dev)
            side.wait_stream(main)
            hot_first = dma_on and _DMA_HOT_FIRST
            if hot_first and do_on:
                _apply_do(layer, do_cfg, xh, out, local, do_route, flat_token, flat_weight, counts_host_dma,
                          [t[:g_hot].view(-1, t.shape[-1]) for t in temps], limit)
            elif hot_first:
                # the cold side is a Python loop of copies + batch launches; issuing the hot grid first keeps the main
                # stream busy meanwhile (2026-09-29 profile: ~0.5 ms/layer main-stream gap before the hot launch)
                la[2] = hot_count
                la[5:9] = [t[:g_hot] for t in temps]
                budget(nsm - ovl)
                try:
                    fn(*la, n_active_host) if n_active_host is not None else fn(*la)
                finally:
                    budget(0)
            D2 = _dma2_prep(layer, dev) if (dma_on and _EXL3_HOST_DMA_MODE == 2) else None
            D = _dma_tables(layer, dev, n_exp) if (dma_on and D2 is None) else None
            if D2 is not None:
                logger.info_once("EXL3 host DMA streaming ACTIVE for prefill: active cold experts only (%d-expert batches, %d slots)"
                                 % (_DMA_B, _DMA_NS))
                act = [e for e in D2["h13"].cold if counts_host_dma[e] > 0 and (dma_cold_fused or counts_host_dma[e] <= FAT_EXPERT_THRESHOLD)]
                bl = [act[i:i + _DMA_B] for i in range(0, len(act), _DMA_B)]
                st2 = _DMA_STATE[dev.index]; slots = []; cev2 = {}
                for j in range(len(bl)):
                    slots.append(st2["rr"]); st2["rr"] = (st2["rr"] + 1) % _DMA_NS
                for j in range(min(_DMA_NS, len(bl))):
                    cev2[j] = _dma2_issue(layer, dev, slots[j], bl[j])
            if D is not None:
                logger.info_once("EXL3 host DMA streaming ACTIVE for prefill (%d-expert batches, %d slots)" % (_DMA_B, _DMA_NS))
                nb = len(D["batches"]); cev = dict(D.pop("pre", {}) or {}); D["pre"] = {}
                for j in range(min(_DMA_NS, nb)):
                    if j not in cev:
                        cev[j] = _dma_issue(layer, j, dev)
            with torch.cuda.stream(side):
                lc = list(la)
                lc[2] = cold_count
                lc[5:9] = [t[g_hot:] for t in temps]
                lc[10], lc[11], lc[12] = ck, ck, ck
                gw = getattr(exllamav3_ext, "xmoe_set_group_width", None) if _EXL3_OVERLAP_GROUP else None
                slot(1); budget(ovl); force(1)
                if gw is not None:
                    gw(_EXL3_OVERLAP_GROUP)
                try:
                    if D2 is not None:
                        for j, ex in enumerate(bl):
                            sl = slots[j]; tabs = D2["tabs"][sl]; n = len(ex)
                            idx = torch.tensor(ex, dtype=torch.long).pin_memory().to(dev, non_blocking=True)
                            side.wait_event(cev2[j])
                            for key, li in (("gate_trellis", 13), ("up_trellis", 16), ("down_trellis", 19)):
                                tabs[key].index_copy_(0, idx, st2["addr"][sl][key][:n]); lc[li] = tabs[key]
                            m = torch.zeros(n_exp + 1, dtype=torch.bool, device=dev); m.index_fill_(0, idx, True)
                            lc[2] = torch.where(m, standard_count, -standard_count)
                            fn(*lc, n_active_host) if n_active_host is not None else fn(*lc)
                            done = torch.cuda.Event(); done.record(side); st2["free"][sl] = done
                            if j + _DMA_NS < len(bl):
                                cev2[j + _DMA_NS] = _dma2_issue(layer, dev, slots[j + _DMA_NS], bl[j + _DMA_NS])
                    elif D is None:
                        fn(*lc, n_active_host) if n_active_host is not None else fn(*lc)
                    else:
                        st = _DMA_STATE[dev.index]
                        lc[13] = D["ptr"]["gate_trellis"]; lc[16] = D["ptr"]["up_trellis"]; lc[19] = D["ptr"]["down_trellis"]
                        for j in range(nb):
                            side.wait_event(cev[j])
                            lc[2] = torch.where(D["bmask"][j], standard_count, -standard_count)
                            fn(*lc, n_active_host) if n_active_host is not None else fn(*lc)
                            done = torch.cuda.Event(); done.record(side); st["free"][j % _DMA_NS] = done
                            if j + _DMA_NS < nb:
                                cev[j + _DMA_NS] = _dma_issue(layer, j + _DMA_NS, dev)
                        nxt = D.get("next")
                        if nxt is not None and getattr(nxt, "_exl3_dma", None) is not None:
                            nd = nxt._exl3_dma   # prefetch the next MoE layer's first batches while attention runs
                            nd["pre"] = {j: _dma_issue(nxt, j, dev) for j in range(min(_DMA_NS, len(nd["batches"])))}
                finally:
                    if gw is not None:
                        gw(0)
                    force(0); budget(0); slot(0)
            if do_on and not hot_first:
                _ch_do = counts.tolist()
                _apply_do(layer, do_cfg, xh, out, local, do_route, flat_token, flat_weight, _ch_do,
                          [t[:g_hot].view(-1, t.shape[-1]) for t in temps], limit)
            elif not hot_first:
                la[2] = hot_count
                la[5:9] = [t[:g_hot] for t in temps]
                budget(nsm - ovl)
                try:
                    fn(*la, n_active_host) if n_active_host is not None else fn(*la)
                finally:
                    budget(0)
            if _FAT_BEFORE_JOIN and fat_possible and fat is not None:
                # integrate-pf: the fat experts (host experts > the fat threshold, reconstructed over PCIe) on the main stream
                # BEFORE the join, overlapping the side-stream cold launch instead of following it. With decode-once the host
                # counts are already known (no extra sync); otherwise the same .item() sync as below, one step earlier.
                if do_on and _ch_do is not None and not dma_on:
                    _thr = _DO_COLD_FAT if _DO_COLD_FAT > 0 else FAT_EXPERT_THRESHOLD
                    _fat_any = any(_ch_do[e] > _thr for e in do_cfg[6])
                else:
                    _fat_any = bool(fat.any().item())
                if _fat_any:
                    _ch_fat = _ch_do if _ch_do is not None else counts.tolist()
                    _fat_ord = local.argsort()
                    apply_exl3_batched_fat(
                        xh, flat_token[_fat_ord], flat_weight[_fat_ord], _ch_fat, inners, limit, FAT_EXPERT_THRESHOLD, out,
                        use_kernel=_fat_kernel_available(),
                        skip=((set(layer._exl3_dma["h13"].cold) if dma_cold_fused else set()) | (do_cfg[4] if do_on else set())) or None)
                _fat_done = True
            main.wait_stream(side)
        else:
            if do_on:
                _apply_do(layer, do_cfg, xh, out, local, do_route, flat_token, flat_weight, counts.tolist(),
                          [t.view(-1, t.shape[-1]) for t in temps], limit)
            else:
                la[2] = hot_count
                fn(*la, n_active_host) if n_active_host is not None else fn(*la)
            force(1)
            try:
                la[10], la[11], la[12] = ck, ck, ck
                la[2] = cold_count
                fn(*la, n_active_host) if n_active_host is not None else fn(*la)
            finally:
                force(0)
    elif do_on:
        _apply_do(layer, do_cfg, xh, out, local, do_route, flat_token, flat_weight, counts.tolist(),
                  [t.view(-1, t.shape[-1]) for t in temps], limit)
    elif n_active_host is not None:
        fn(*args, n_active_host)
    else:
        fn(*args)

    if not _fat_done and fat_possible and fat is not None and bool(fat.any().item()):
        fat_order = local.argsort()
        apply_exl3_batched_fat(
            xh,
            flat_token[fat_order],
            flat_weight[fat_order],
            counts.tolist(),
            inners,
            limit,
            FAT_EXPERT_THRESHOLD,
            out,
            use_kernel=_fat_kernel_available(),
            skip=((set(layer._exl3_dma["h13"].cold) if dma_cold_fused else set()) | (do_cfg[4] if do_on else set())) or None,
        )
    return out


# host-expert project (2026-09-28): EXL3_EXPERT_STATS=<dir> counts routed-expert hits per layer (graph-safe index_add into
# persistent GPU buffers; decode vs prefill split by batch rows) and dumps them every EXL3_EXPERT_STATS_EVERY calls (eager only).
_EXL3_EXPERT_STATS = os.environ.get("EXL3_EXPERT_STATS", "")
_EXL3_STATS_EVERY = int(os.environ.get("EXL3_EXPERT_STATS_EVERY", "400"))
_EXL3_STATS_LAYERS: dict = {}
_EXL3_STATS_CALLS = [0]


def _expert_stats_count(layer, ids, tokens):
    key = getattr(layer, "layer_name", None) or getattr(layer, "prefix", None) or str(id(layer))
    buf = _EXL3_STATS_LAYERS.get(key)
    if buf is None:
        n = len(getattr(layer, "_exl3_inners", [])) or int(ids.max().item()) + 1
        buf = torch.zeros(2, n, dtype=torch.float64, device=ids.device)
        _EXL3_STATS_LAYERS[key] = buf
    row = 0 if tokens <= 64 else 1   # 0 = decode-sized batches, 1 = prefill chunks
    flat = ids.reshape(-1)
    buf[row].index_add_(0, flat.clamp(min=0), torch.ones_like(flat, dtype=torch.float64))
    _EXL3_STATS_CALLS[0] += 1
    if _EXL3_STATS_CALLS[0] % _EXL3_STATS_EVERY == 0 and not torch.cuda.is_current_stream_capturing():   # graph-safe dump
        try:
            import torch.distributed as dist
            rank = dist.get_rank() if dist.is_initialized() else 0
        except Exception:
            rank = 0
        if rank == 0:
            os.makedirs(_EXL3_EXPERT_STATS, exist_ok=True)
            torch.save({k: v.cpu() for k, v in _EXL3_STATS_LAYERS.items()}, os.path.join(_EXL3_EXPERT_STATS, "expert_stats.pt.tmp"))
            os.replace(os.path.join(_EXL3_EXPERT_STATS, "expert_stats.pt.tmp"), os.path.join(_EXL3_EXPERT_STATS, "expert_stats.pt"))

# (2026-10-19) EXL3_HOST_CACHE=<slots> -- a VRAM cache for host-RAM (cold) experts.
# The fused kernels read every expert through the device-side pointer tables (_exl3_ptrs[*_trellis], read at run time, also
# inside CUDA graphs), so caching a cold expert = copy its trellis rows into a VRAM slot (copy engine, side stream) and, once the
# copy has landed, point its three table entries (and the eager paths' LinearEXL3 views) at the slot. The hot/cold split is left
# as it is: cached experts still run in the side-stream cold launch, reading VRAM instead of PCIe, so results are bit-identical.
# Hotness: one graph-safe index_add per MoE layer per decode-sized call into a shared count buffer; every EXL3_HOST_CACHE_EVERY
# engine steps (default 16) the counts are snapshotted asynchronously, folded into exponentially decayed scores
# (EXL3_HOST_CACHE_DECAY, default 0.7), and the top <slots> cold experts become the target set; at most EXL3_HOST_CACHE_MOVES
# (default 8) admissions per rebalance, an eviction only when the newcomer beats the victim by EXL3_HOST_CACHE_HYST (1.5x).
# Eviction resets the victim's pointers to host on the model stream before the slot is overwritten (the copy stream waits on
# an event recorded after the reset, which follows every kernel that could still read the slot: the cold launch's side stream
# joins the model stream before the layer ends). Rank 0 logs the cached share of cold decode routes every
# EXL3_HOST_CACHE_LOG rebalances (default 50).
# v2 (2026-10-19, EXL3_HOST_CACHE_HOT=1): a cached expert also leaves the cold launch for decode-sized calls. Each cached layer
# gets a decode-only copy of its cold mask (_exl3_cold_mask_dec, read by the fused routing prep inside the graphs); an admitted
# expert's bit is cleared once its VRAM copy has landed and its pointers point at the slot, so it runs in the hot flat kernel
# with the VRAM experts; an eviction sets the bit again before the pointers go back to host RAM (both on the model stream, in
# order with every kernel). Prefill paths keep the static mask.
_HC_SLOTS = int(os.environ.get("EXL3_HOST_CACHE", "0") or 0)
_HC_HOT = os.environ.get("EXL3_HOST_CACHE_HOT", "0") == "1"
_HC = None


class _HostExpertCache:
    def __init__(self, slots: int, device, shape13, shape2):
        import numpy as np
        self.np = np
        self.S = slots
        self.dev = device
        self.shape13, self.shape2 = tuple(shape13), tuple(shape2)
        self.pool13 = torch.empty((slots,) + self.shape13, dtype=torch.int16, device=device)
        self.pool2 = torch.empty((slots,) + self.shape2, dtype=torch.int16, device=device)
        self.maxl, self.maxn = 64, 385
        self.acc = torch.zeros(self.maxl, self.maxn, dtype=torch.float32, device=device)
        self.ones = torch.ones(8192, dtype=torch.float32, device=device)
        self.snap = torch.zeros(self.maxl, self.maxn, dtype=torch.float32).pin_memory()
        self.snap_ev = None
        self.score = np.zeros((self.maxl, self.maxn), dtype=np.float64)
        self.cmask = np.zeros((self.maxl, self.maxn), dtype=bool)        # cached
        self.coldmask = np.zeros((self.maxl, self.maxn), dtype=bool)     # host-resident
        self.layers = []
        self.free = list(range(slots))[::-1]
        self.cached = {}          # (li, e) -> slot
        self.pending = []         # (li, e, slot, event)
        self.copy_stream = torch.cuda.Stream(device)
        self.every = int(os.environ.get("EXL3_HOST_CACHE_EVERY", "16"))
        self.moves = int(os.environ.get("EXL3_HOST_CACHE_MOVES", "8"))
        self.decay = float(os.environ.get("EXL3_HOST_CACHE_DECAY", "0.7"))
        self.hyst = float(os.environ.get("EXL3_HOST_CACHE_HYST", "1.5"))
        self.log_every = int(os.environ.get("EXL3_HOST_CACHE_LOG", "50"))
        self.step = self.reb = self.nmoves = 0
        self.win_hit = self.win_cold = 0.0
        self.cand = None

    def register(self, layer, h13, h2, inners) -> bool:
        if len(self.layers) >= self.maxl or len(inners) + 1 > self.maxn:
            return False
        if tuple(h13.host.shape[1:]) != self.shape13 or tuple(h2.host.shape[1:]) != self.shape2:
            return False
        p = layer._exl3_ptrs
        tg, tu, td = p["gate_trellis"], p["up_trellis"], p["down_trellis"]
        host = {}
        for e in h13.cold:
            i = h13.slot[e][1]
            host[e] = (i, int(h13.host_alias[i][0].data_ptr()), int(h13.host_alias[i][1].data_ptr()), int(h2.host_alias[i].data_ptr()))
        idx = torch.tensor(h13.cold, dtype=torch.long, device=tg.device)
        g, u, d = tg[idx].tolist(), tu[idx].tolist(), td[idx].tolist()
        if any((g[j], u[j], d[j]) != host[e][1:] for j, e in enumerate(h13.cold)):
            logger.warning("EXL3 host cache: %s pointer tables do not match the host rows; layer not cached", getattr(layer, "layer_name", "?"))
            return False
        li = len(self.layers)
        orig = {e: (inners[e]["gate"].trellis, inners[e]["up"].trellis, inners[e]["down"].trellis) for e in h13.cold}
        cm_dec = None
        if _HC_HOT and getattr(layer, "_exl3_cold_mask", None) is not None:
            cm_dec = layer._exl3_cold_mask.clone()
            layer._exl3_cold_mask_dec = cm_dec
        self.layers.append({"layer": layer, "n": len(inners), "h13": h13, "h2": h2, "tg": tg, "tu": tu, "td": td,
                            "host": host, "inners": inners, "orig": orig, "cm_dec": cm_dec})
        self.coldmask[li, h13.cold] = True
        layer._exl3_hc_row = li
        self.cand = None
        return True

    def count(self, layer, ids):
        li = getattr(layer, "_exl3_hc_row", None)
        if li is None:
            return
        n = self.layers[li]["n"]
        flat = torch.remainder(ids.reshape(-1), n + 1)          # -1 padding -> sentinel column n
        self.acc[li].index_add_(0, flat, self.ones[: flat.numel()])

    def _set_ptrs(self, li, e, ptrs):
        L = self.layers[li]
        for t, v in zip((L["tg"], L["tu"], L["td"]), ptrs):
            t[e].fill_(v)

    def _evict(self, key):
        li, e = key
        k = self.cached.pop(key)
        L = self.layers[li]
        if L["cm_dec"] is not None:
            L["cm_dec"][e].fill_(True)
        self._set_ptrs(li, e, L["host"][e][1:])
        g, u, d = L["orig"][e]
        L["inners"][e]["gate"].trellis, L["inners"][e]["up"].trellis, L["inners"][e]["down"].trellis = g, u, d
        self.cmask[li, e] = False
        return k

    def _admit(self, key, k):
        li, e = key
        L = self.layers[li]
        i = L["host"][e][0]
        ev0 = torch.cuda.Event()
        ev0.record(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(ev0)
            self.pool13[k].copy_(L["h13"].host[i], non_blocking=True)
            self.pool2[k].copy_(L["h2"].host[i], non_blocking=True)
            ev1 = torch.cuda.Event()
            ev1.record(self.copy_stream)
        self.pending.append((key, k, ev1))
        self.nmoves += 1

    def _poll(self):
        keep = []
        for key, k, ev in self.pending:
            if not ev.query():
                keep.append((key, k, ev)); continue
            li, e = key
            L = self.layers[li]
            sg, su, sd = self.pool13[k][0], self.pool13[k][1], self.pool2[k]
            self._set_ptrs(li, e, (int(sg.data_ptr()), int(su.data_ptr()), int(sd.data_ptr())))
            L["inners"][e]["gate"].trellis, L["inners"][e]["up"].trellis, L["inners"][e]["down"].trellis = sg, su, sd
            if L["cm_dec"] is not None:
                L["cm_dec"][e].fill_(False)
            self.cached[key] = k
            self.cmask[li, e] = True
        self.pending = keep

    def _candidates(self):
        np = self.np
        if self.cand is None:
            li, e = np.nonzero(self.coldmask)
            self.cand = (li, e)
        return self.cand

    def _update(self, counts):
        np = self.np
        nl = len(self.layers)
        self.score[:nl] = self.score[:nl] * self.decay + counts[:nl]
        cold = self.coldmask[:nl]
        self.win_cold += float(counts[:nl][cold].sum())
        self.win_hit += float(counts[:nl][self.cmask[:nl] & cold].sum())
        li, e = self._candidates()
        sc = self.score[li, e]
        k = min(self.S, sc.size)
        top = np.argpartition(-sc, k - 1)[:k] if k < sc.size else np.arange(sc.size)
        top = top[sc[top] > 0.5]
        top = top[np.argsort(-sc[top])]
        desired = {(int(li[j]), int(e[j])) for j in top}
        busy = {key for key, _, _ in self.pending}
        adds = [(int(li[j]), int(e[j])) for j in top if (int(li[j]), int(e[j])) not in self.cached and (int(li[j]), int(e[j])) not in busy]
        moves = 0
        victims = None
        for key in adds:
            if moves >= self.moves:
                break
            if self.free:
                slot = self.free.pop()
            else:
                if victims is None:
                    victims = sorted((self.score[v], v) for v in self.cached if v not in desired)
                if not victims:
                    break
                vs, v = victims.pop(0)
                if vs * self.hyst >= self.score[key]:
                    break
                slot = self._evict(v)
            self._admit(key, slot)
            moves += 1

    def on_step(self):
        self.step += 1
        if self.pending:
            self._poll()
        if self.step % self.every:
            return
        nl = len(self.layers)
        if self.snap_ev is not None and self.snap_ev.query():
            counts = self.snap[:nl].numpy().astype(self.np.float64)
            self.snap_ev = None
            self._update(counts)
            self.reb += 1
            if self.log_every and self.reb % self.log_every == 0:
                try:
                    import torch.distributed as dist
                    r0 = (not dist.is_initialized()) or dist.get_rank() == 0
                except Exception:
                    r0 = True
                if r0:
                    logger.info("EXL3 host cache: %d/%d slots cached, %d moves; cold decode routes served from VRAM %.1f%% (last %d rebalances)",
                                len(self.cached), self.S, self.nmoves, 100.0 * self.win_hit / max(1.0, self.win_cold), self.log_every)
                self.win_hit = self.win_cold = 0.0
        if self.snap_ev is None:
            st = torch.cuda.current_stream(self.dev)
            self.snap[:nl].copy_(self.acc[:nl], non_blocking=True)
            self.acc[:nl].zero_()
            ev = torch.cuda.Event()
            ev.record(st)
            self.snap_ev = ev


def _hc_patch_runner():
    try:
        from vllm.v1.worker.gpu import model_runner as _mr
    except Exception as exc:
        logger.warning("EXL3 host cache: V2 model runner not found (%r); cache inactive", exc)
        return
    orig = _mr.GPUModelRunner.execute_model
    if getattr(orig, "_ds41_hc", False):
        return

    def execute_model(self, scheduler_output, *a, **k):
        dummy = k.get("dummy_run", a[1] if len(a) > 1 else False)
        if _HC is not None and not dummy and not torch.cuda.is_current_stream_capturing():
            try:
                _HC.on_step()
            except Exception as exc:
                getattr(logger, "warning_once", logger.warning)("EXL3 host cache step failed: %r", exc)
        return orig(self, scheduler_output, *a, **k)

    execute_model._ds41_hc = True
    _mr.GPUModelRunner.execute_model = execute_model


def _hc_register(layer, h13, h2, inners):
    global _HC
    if _HC is None:
        dev = h13.gpu.device if h13.gpu.numel() else torch.device("cuda", torch.cuda.current_device())
        _HC = _HostExpertCache(_HC_SLOTS, dev, h13.host.shape[1:], h2.host.shape[1:])
        _hc_patch_runner()
        logger.info("EXL3 host cache: %d VRAM slots (%.2f GiB) for host-RAM experts, rebalance every %d steps",
                    _HC_SLOTS, (_HC.pool13.numel() + _HC.pool2.numel()) * 2 / 2**30, _HC.every)
    if not _HC.register(layer, h13, h2, inners):
        logger.info("EXL3 host cache: %s not cached (shape/size)", getattr(layer, "layer_name", "?"))


# (2026-10-19) EXL3_CPU_EXPERTS=1 -- host-RAM (cold, not VRAM-cached) experts of decode-sized calls
# (tokens <= EXL3_CPU_EXPERTS_MAX_TOKENS, max 64) are computed by a per-rank CPU pool (AVX-512 VNNI/VBMI EXL3 MUL1 3-bit kernel,
# cpuexp/cpuexp_rt.cpp) instead of the PCIe cold kernel. Per MoE layer, on the side stream (CUDA-graph safe,
# constant flag values): publish kernel (x fp16 + compact cold routes -> pinned mapped mailbox, ready flag) -> cuStreamWaitValue32
# (done) -> reset -> combine kernel (out += CPU rows, atomics) -> join. The main stream runs the hot experts (VRAM + cache-v2
# cached) on all SMs but EXL3_CPU_EXPERTS_SMS. Prefill / > 64 tokens, MCG (drafter) layers and cold packs at another K keep
# the PCIe path. Accuracy: EXL3_CPU_EXPERTS_PREC=2 (default) = hi/lo two-pass int8 activations (~0.04% rel per route vs the
# exact decode, int8 alone ~1.1%). The binding + libraries come from EXL3_CPU_EXPERTS_LIB (mount it into the container).
# integrate2 (2026-10-19): shorter CPU leg + shorter GPU wait (cpuexp/cpuexp_rt.cpp header):
#   EXL3_CPU_EXPERTS_SCHED=2 (integrate3 default 1 = the integrate/ job; integrate2 defaulted to 2): balanced k-block split of the gate/up work, down GEMV + output
#     transform merged per H band, flag-tree barriers with weight prefetch while waiting, job end = counter;
#     _G1 / _G3 / _KCH_KB / _PF_LINES / _BARRIER: its knobs (defaults 1 / 0 / 24 / 2048 / 2), _PREC=3 + _HILO_MAX_M: hi/lo per job
#     while every expert has <= that many rows, else int8;
#   EXL3_CPU_EXPERTS_WAIT=1 (integrate3 default 0 = cuStreamWaitValue32 + combine kernel; integrate2 defaulted to 1): one fused spin-wait + combine kernel on
#     EXL3_CPU_EXPERTS_WAIT_CTAS CTAs (default 8 = the reserved SMs);
#   EXL3_CPU_EXPERTS_PROF=N: per-job timing summary every N jobs per rank in the server log (0 = off), EXL3_CPU_EXPERTS_PROF_FILE:
#     raw per-job records (binary, cpuexp_rt.read_prof_file; "%r" -> rank), path inside the container;
#   EXL3_HOST_THP=1: MADV_HUGEPAGE on the pinned host expert rows before cudaHostRegister (2 MB pages; default off);
#   EXL3_CPU_EXPERTS_ISOLATE=1: move the worker's own threads off the pool cores and their SMT siblings (default off).
_CPU_EXPERTS = os.environ.get("EXL3_CPU_EXPERTS", "0") == "1"
# integrate-pf (2026-10-20): EXL3_CPU_EXPERTS_PREFILL=1 -- the host-RAM experts of PREFILL calls on the same per-rank CPU pool
# (cpuexp_pf.h / cpuexp_pf.cpp: GEMM-path kernel, every trellis tile decoded once per call; separate pinned mailbox; eager only).
# Per prefill MoE layer (> EXL3_CPU_EXPERTS_MAX_TOKENS tokens, host DMA off) the experts are assigned on the host after the routing
# sync that decode-once needs anyway:
#   main stream : decode-once (or, below EXL3_DO_MIN_TOKENS, the fused kernel) = VRAM experts + VRAM-cached host experts (cache v2),
#                 then the fat path (host experts > VLLM_EXL3_FAT_THRESHOLD rows, reconstruct over PCIe) BEFORE the join
#   side stream : gather x / weights of the CPU routes -> D2H -> ready -> [hybrid: host experts with > EXL3_CPU_PF_HYB_ROWS rows,
#                 the EXL3_CPU_PF_GPU_TOP busiest, the route-budget overflow: PCIe group kernel] -> wait done -> H2D fp16 partials ->
#                 combine into out
#   CPU pool    : host experts not VRAM-cached with 1 .. min(EXL3_CPU_PF_HYB_ROWS, fat threshold) rows, <= EXL3_CPU_PF_MAX_ROWS routes
# The 128-token upper layers of prefill chunks (replay rows) take this path too: for their ~3-6 rows per CPU expert the GEMM-path
# kernel is 1.7-3x the decode-sized hi/lo GEMV kernel (our CPU-prefill kernel benchmark). EXL3_CPU_EXPERTS_MAX_TOKENS=128 (the
# study's sketch) instead serves calls up to 128 tokens with the decode-sized path (async, no routing sync; CE_MAX_T is 128 now).
# Off (default): behaviour == integrate/ (64 tokens, no prefill path, fat path after the join unless EXL3_FAT_BEFORE_JOIN=1).
# integrate3 (2026-10-20) = integrate2 + integrate-pf: both feature sets independent and env-gated; all new knobs off ==
# integrate/ (incl. EXL3_CPU_EXPERTS_SCHED / _WAIT, which default to 1 / 0 here -- integrate2 defaulted them to 2 / 1).
# The prefill job type runs on the same pool under either decode schedule.
_CPU_PF = _CPU_EXPERTS and os.environ.get("EXL3_CPU_EXPERTS_PREFILL", "0") == "1"
_CPU_MAX_T = max(1, min(128 if _CPU_PF else 64, int(os.environ.get("EXL3_CPU_EXPERTS_MAX_TOKENS", "64") or 64)))
_CPU_LIB = os.environ.get("EXL3_CPU_EXPERTS_LIB", "/opt/recipe/cpuexp/build")
_CPU_RESERVE_SMS = int(os.environ.get("EXL3_CPU_EXPERTS_SMS", "8") or 0)
_CPU_RT = None          # _CpuExpertRuntime of this process (TP rank)
_CPU_FAILED = False
# hybrid split (CPU-prefill study: the busiest CPU-eligible experts back on the PCIe kernel only pays when the CPU leg is slower
# than decode-once, i.e. > ~11 ms per hit layer with two pools; its projection prefers no split at 4.0+ GHz) -> default = the fat
# threshold = no hybrid split. Set e.g. 96-128 if the full-socket benchmark lands in the 11-25 ms band.
_CPU_PF_HYB = int(os.environ.get("EXL3_CPU_PF_HYB_ROWS", "0") or 0) or FAT_EXPERT_THRESHOLD
# ... and/or the N busiest CPU-eligible experts of every call (the study's 'j busiest' hybrid; pays on small chunks, where the CPU
# leg is per-expert / DRAM bound: small1k projection 114 -> 94 ms per chunk at j ~ 10-25). Default 0 = off.
_CPU_PF_GPU_TOP = max(0, int(os.environ.get("EXL3_CPU_PF_GPU_TOP", "0") or 0)); _CPU_PF_TOP_SMALL = max(0, int(os.environ.get("EXL3_CPU_PF_TOP_SMALL", "0") or 0)); _CPU_PF_TOP_SMALL_MIN = int(os.environ.get("EXL3_CPU_PF_TOP_SMALL_MIN", "129") or 129); _CPU_PF_TOP_SMALL_MAX = int(os.environ.get("EXL3_CPU_PF_TOP_SMALL_MAX", "1024") or 1024); _CPU_PF_TOP_HI = max(0, int(os.environ.get("EXL3_CPU_PF_TOP_HI", "0") or 0)); _CPU_PF_TOP_HI_MIN = int(os.environ.get("EXL3_CPU_PF_TOP_HI_MIN", "1025") or 1025)   # n25/n90 (TOP_HI: count for HI_MIN..TOP_SMALL_MAX): the 'j busiest' hybrid for small eager calls only (line-neutral edit: Triton cache keys hold line numbers)
_CPU_PF_MAX_ROWS = max(64, int(os.environ.get("EXL3_CPU_PF_MAX_ROWS", "8192") or 8192))   # CPU routes per call (mailbox, VRAM staging)
_CPU_PF_MIN_TOKENS = max(_CPU_MAX_T + 1, int(os.environ.get("EXL3_CPU_PF_MIN_TOKENS", "0") or 0))
_CPU_PF_CACHED_DO = os.environ.get("EXL3_CPU_PF_CACHED_DO", "1") == "1"    # VRAM-cached host experts join decode-once
_CPU_PF_NODO = os.environ.get("EXL3_CPU_PF_NODO", "1") == "1"              # also below EXL3_DO_MIN_TOKENS (hot experts: fused kernel)
_CPU_PF_LOG = int(os.environ.get("EXL3_CPU_PF_LOG", "4000") or 0)          # rank-0 stats line every N prefill calls (0 = off)
# fat path before the join (study: helps without the CPU leg too: the fat experts' PCIe reconstruct overlaps the side stream)
_FAT_BEFORE_JOIN = os.environ.get("EXL3_FAT_BEFORE_JOIN", "1" if _CPU_PF else "0") == "1"


def _cpu_smt_siblings(c: int) -> set:
    try:
        txt = open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().strip()
        out = set()
        for part in txt.split(","):
            if "-" in part:
                a_, b_ = part.split("-"); out |= set(range(int(a_), int(b_) + 1))
            elif part:
                out.add(int(part))
        return out
    except Exception:
        return {c, c + 96} if c < 96 else {c, c - 96}   # 96 cores, cpu c + 96 = SMT sibling


def _cpu_isolate_threads(pool_cpus: set, allowed) -> None:
    """EXL3_CPU_EXPERTS_ISOLATE=1 (integrate2): keep this worker's own threads (the busy-polling main thread, NCCL / gloo / ZMQ /
    torch threads) off every expert-pool core and its SMT sibling, for all ranks. The pools split each job statically and end it
    with barriers, so one pool thread sharing its core with a busy thread sets the job time (round 3 r3cores8: pools on all 8
    cores of a CCD -> rank-1 mean job 484 us vs 242 us on rank 0, agentic -16 % tok/s; with 7 cores the busy main thread still
    lands on SMT siblings of pool cores, e.g. cpu 118 = core 22). Runs before the pool threads start (they pin themselves);
    threads created later inherit the main thread's mask."""
    try:
        cur = set(allowed) if allowed is not None else set(os.sched_getaffinity(0))
        busy = set()
        for c in pool_cpus:
            busy |= _cpu_smt_siblings(c)
        keep = sorted(cur - busy)
        if len(keep) < 4:
            logger.warning("EXL3 CPU host experts: ISOLATE skipped, only %d CPUs left outside the pools", len(keep))
            return
        moved = failed = 0
        for t in os.listdir("/proc/self/task"):
            try:
                os.sched_setaffinity(int(t), keep)
                moved += 1
            except Exception:
                failed += 1
        logger.info("EXL3 CPU host experts: ISOLATE -- %d worker threads restricted to %d CPUs outside the expert pools and their "
                    "SMT siblings (%s%s)", moved, len(keep), ",".join(map(str, keep[:12])), "..." if len(keep) > 12 else "")
        if failed:
            logger.info("EXL3 CPU host experts: ISOLATE -- %d threads could not be moved", failed)
    except Exception as exc:
        getattr(logger, "warning_once", logger.warning)("EXL3 CPU host experts: ISOLATE failed: %r", exc)


def _cpu_env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


class _CpuExpertRuntime:
    """One per worker process: mailbox (pinned, mapped), CPU pool + watchdog, device scratch, per-layer slots."""

    def __init__(self, dev, tp_rank: int, tp_size: int, H: int, I: int):
        import sys as _sys
        import ctypes
        pydir = os.path.dirname(_CPU_LIB.rstrip("/")) if os.path.basename(_CPU_LIB.rstrip("/")) == "build" else _CPU_LIB
        if pydir not in _sys.path:
            _sys.path.insert(0, pydir)
        import cpuexp_rt as CR
        self.C, self.CR, self.dev = ctypes, CR, dev
        self.L = CR.load_rt(_CPU_LIB)
        self.G = CR.load_gpu(_CPU_LIB)
        rc = self.G.cpg_init(int(dev.index if dev.index is not None else torch.cuda.current_device()))
        if rc != 0:
            raise RuntimeError(f"cpg_init failed: {self.G.cpg_last_error().decode()}")
        try:
            allowed = os.sched_getaffinity(0)
        except Exception:
            allowed = None
        cpus = CR.rank_cpus(tp_rank, tp_size, cores_per_ccd=_cpu_env_int("EXL3_CPU_EXPERTS_CORES_PER_CCD", 7),
                            spec=os.environ.get("EXL3_CPU_EXPERTS_CPUS", "") or None, allowed=allowed)
        nthr = _cpu_env_int("EXL3_CPU_EXPERTS_THREADS", 0)
        if nthr > 0:
            cpus = cpus[:nthr]
        if not cpus:
            raise RuntimeError("no CPUs for the expert pool (EXL3_CPU_EXPERTS_CPUS / affinity)")
        if _cpu_env_int("EXL3_CPU_EXPERTS_ISOLATE", 0) == 1:
            all_pools = set()
            for r in range(max(1, tp_size)):
                all_pools |= set(CR.rank_cpus(r, tp_size, cores_per_ccd=_cpu_env_int("EXL3_CPU_EXPERTS_CORES_PER_CCD", 7),
                                              spec=os.environ.get("EXL3_CPU_EXPERTS_CPUS", "") or None, allowed=allowed))
            _cpu_isolate_threads(all_pools, allowed)
        self.max_T = _CPU_MAX_T
        self.max_rows = CR.MAX_ROWS if self.max_T > 64 else 512   # integrate/ sizing up to 64 tokens (same K-split choices)
        ms = 1_000_000
        cfg = CR.default_cfg(H=H, I=I, max_T=self.max_T, max_rows=self.max_rows, prec=_cpu_env_int("EXL3_CPU_EXPERTS_PREC", 2),
                             rank=tp_rank, log_s=_cpu_env_int("EXL3_CPU_EXPERTS_LOG_S", 120),
                             pfd=_cpu_env_int("EXL3_CPU_EXPERTS_PFD", 8), mwaitx=_cpu_env_int("EXL3_CPU_EXPERTS_MWAITX", 1),
                             mwait_hint=_cpu_env_int("EXL3_CPU_EXPERTS_MWAIT_HINT", 0xF0),
                             ks_gu=_cpu_env_int("EXL3_CPU_EXPERTS_KS_GU", 0), ks_d=_cpu_env_int("EXL3_CPU_EXPERTS_KS_D", 0),
                             spin_ns=_cpu_env_int("EXL3_CPU_EXPERTS_SPIN_MS", 50) * ms,
                             wd_claim_ns=_cpu_env_int("EXL3_CPU_EXPERTS_WD_CLAIM_MS", 50) * ms,
                             wd_run_ns=_cpu_env_int("EXL3_CPU_EXPERTS_WD_RUN_MS", 250) * ms,
                             sched=_cpu_env_int("EXL3_CPU_EXPERTS_SCHED", 1), prof_every=_cpu_env_int("EXL3_CPU_EXPERTS_PROF", 0),
                             pf_lines=_cpu_env_int("EXL3_CPU_EXPERTS_PF_LINES", 2048),
                             hilo_max_m=_cpu_env_int("EXL3_CPU_EXPERTS_HILO_MAX_M", 2), g1=_cpu_env_int("EXL3_CPU_EXPERTS_G1", 1),
                             g3=_cpu_env_int("EXL3_CPU_EXPERTS_G3", 0), kch_kb=_cpu_env_int("EXL3_CPU_EXPERTS_KCH_KB", 24),
                             barrier=_cpu_env_int("EXL3_CPU_EXPERTS_BARRIER", 2))
        cfg.reserved[2] = max(0, _cpu_env_int("EXL3_CPU_EXPERTS_ROWCOST", 0)); cfg.reserved[3] = 1 if _cpu_env_int("EXL3_CPU_EXPERTS_RES16", 0) == 1 else 0; nbytes = int(self.L.cert_mbox_bytes(H, self.max_T))  # 2026-11-28: >0 = cost-weighted phase-1 split (needs the patched cpuexp runtime; older builds ignore it)
        dptr = ctypes.c_uint64(0)
        host = self.G.cpg_mbox_alloc(nbytes, ctypes.byref(dptr))
        if not host:
            raise RuntimeError(f"cpg_mbox_alloc failed: {self.G.cpg_last_error().decode()}")
        self.mbox_dev = int(dptr.value)
        self.rt = CR.CpuRuntime(self.L, cfg, cpus, mbox_host=int(host), mbox_bytes=nbytes)
        pfile = os.environ.get("EXL3_CPU_EXPERTS_PROF_FILE", "")
        if pfile and cfg.prof_every > 0:
            pfile = pfile.replace("%r", str(tp_rank))
            rc = self.rt.set_prof_file(pfile)
            logger.info("EXL3 CPU host experts: raw per-job records -> %s (%s)", pfile, "ok" if rc == 0 else f"failed {rc}")
        self.scratch = torch.zeros(int(self.G.cpg_scratch_ints()), dtype=torch.int32, device=dev)
        self.H, self.I, self.n_slots = H, I, 0
        self.pub_ctas = _cpu_env_int("EXL3_CPU_EXPERTS_PUB_CTAS", 0)
        self.wait_mode = 1 if _cpu_env_int("EXL3_CPU_EXPERTS_WAIT", 0) == 1 else 0
        self.wait_ctas = max(0, min(64, _cpu_env_int("EXL3_CPU_EXPERTS_WAIT_CTAS", 8)))
        self.launch = CR.CpgLaunch()
        self.cpus = cpus
        import atexit
        atexit.register(self.close)
        logger.info("EXL3 CPU host experts (integrate3): rank %d pool of %d threads on cpus %d..%d, prec %d, sched %d (g1 %d, g3 %d, "
                    "pf %d, barrier %d), GPU wait %s, <= %d tokens, %d reserved SMs, mailbox %.1f MiB, prof every %d jobs, rowcost %d, fp16 results %d",
                    tp_rank, len(cpus), cpus[0], cpus[-1], cfg.prec, cfg.sched, cfg.g1, cfg.g3, cfg.pf_lines, cfg.barrier,
                    f"spin x {self.wait_ctas or 8} CTAs" if self.wait_mode else "memop", self.max_T, _CPU_RESERVE_SMS, nbytes / 2**20,
                    cfg.prof_every, int(cfg.reserved[2]), int(cfg.reserved[3]))
        self.pf = None
        if _CPU_PF:
            try:
                self.pf = _CpuPrefill(self, dev, tp_rank, H)
            except Exception as exc:   # the decode path stays on; prefill keeps the PCIe path
                logger.warning("EXL3 CPU host experts: prefill job type DISABLED (%r)", exc)
                self.pf = None

    def close(self):
        rt = getattr(self, "rt", None)
        if rt is not None:
            self.rt = None
            rt.close()

    def register(self, layer, h13, h2) -> bool:
        name = getattr(layer, "layer_name", "?")
        flags = getattr(layer, "_exl3_codebook_flags", None)
        why = None
        if flags is None or not (flags[1] and flags[3] and flags[5]) or (flags[0] or flags[2] or flags[4]):
            why = "codebook is not MUL1"
        elif int(getattr(layer, "_exl3_bits", 0)) != 3 or int(getattr(layer, "_exl3_cold_k", 3)) != 3 or _EXL3_COLD_ON_GPU:
            why = "not 3-bit host rows"
        elif int(layer._exl3_hidden_size) != self.H or int(layer._exl3_intermediate_local) != self.I:
            why = "shape"
        elif len(h13.cold) == 0 or h13.host.device.type != "cpu" or len(getattr(layer, "_exl3_inners", [])) + 1 > 512:
            why = "no pinned host rows"
        elif self.n_slots >= self.CR.MAX_SLOTS:
            why = "slot table full"
        if why:
            logger.info("EXL3 CPU host experts: %s keeps the PCIe path (%s)", name, why)
            return False
        n_exp = len(layer._exl3_inners)
        cold = torch.tensor(h13.cold, dtype=torch.long, device=layer.w13_suh.device)
        keep = {"s13u": layer.w13_suh.index_select(0, cold).to("cpu").contiguous(),
                "s13v": layer.w13_svh.index_select(0, cold).to("cpu").contiguous(),
                "s2u": layer.w2_suh.index_select(0, cold).to("cpu").contiguous(),
                "s2v": layer.w2_svh.index_select(0, cold).to("cpu").contiguous()}
        descs = [self.CR.CeExpertDesc() for _ in range(n_exp)]
        for i, e in enumerate(h13.cold):
            descs[e] = self.CR.CeExpertDesc(
                g_tr=h13.host[i, 0].data_ptr(), u_tr=h13.host[i, 1].data_ptr(), d_tr=h2.host[i].data_ptr(),
                g_suh=keep["s13u"][i, 0].data_ptr(), g_svh=keep["s13v"][i, 0].data_ptr(),
                u_suh=keep["s13u"][i, 1].data_ptr(), u_svh=keep["s13v"][i, 1].data_ptr(),
                d_suh=keep["s2u"][i].data_ptr(), d_svh=keep["s2v"][i].data_ptr())
        slot = self.n_slots
        n_host = self.rt.register(slot, descs, 0)
        self.n_slots += 1
        layer._exl3_cpu_keep = keep
        layer._exl3_cpu_slot = slot
        logger.info("EXL3 CPU host experts: %s -> slot %d (%d host experts)", name, slot, n_host)
        return True

    def enqueue(self, stream, slot, xh, cnt, tok, ws, out, limit) -> int:
        a = self.launch
        a.mbox_dev = self.mbox_dev
        a.xh, a.cnt, a.tok, a.w, a.out = xh.data_ptr(), cnt.data_ptr(), tok.data_ptr(), ws.data_ptr(), out.data_ptr()
        a.scratch = self.scratch.data_ptr()
        a.slot, a.T, a.H = slot, int(xh.shape[0]), int(xh.shape[1])
        a.n_exp, a.N, a.max_T = int(cnt.numel()) - 1, int(tok.numel()), self.max_T
        a.limit = float(limit) if (limit is not None and limit > 0) else 0.0
        a.pub_ctas = self.pub_ctas
        a.wait_mode, a.wait_ctas = self.wait_mode, self.wait_ctas
        return int(self.G.cpg_enqueue(self.C.c_void_p(stream.cuda_stream), self.C.byref(a)))

    def prof(self) -> dict:
        return self.rt.prof() if self.rt is not None else {}

    def stats(self) -> dict:
        return self.rt.stats() if self.rt is not None else {}


def _cpu_register(layer, h13, h2) -> None:
    global _CPU_RT, _CPU_FAILED
    if _CPU_FAILED:
        return
    try:
        if _CPU_RT is None:
            dev = h13.gpu.device if h13.gpu.numel() else torch.device("cuda", torch.cuda.current_device())
            tp_rank, tp_size = _resolve_tp_geometry(layer)
            _CPU_RT = _CpuExpertRuntime(dev, tp_rank, tp_size, int(layer._exl3_hidden_size), int(layer._exl3_intermediate_local))
        _CPU_RT.register(layer, h13, h2)
    except Exception as exc:
        _CPU_FAILED = True
        logger.warning("EXL3 CPU host experts DISABLED (PCIe path everywhere): %r", exc)
        if _CPU_RT is not None:
            try:
                _CPU_RT.close()
            except Exception:
                pass
        _CPU_RT = None


def _cpu_split_launch(layer, x2d, xh, out, standard_count, token_sorted, weight_sorted, fp_cold, fp_hot, args, fn,
                      n_active_host, limit) -> bool:
    """Decode-sized split launch with the cold experts on the CPU. False = declined before anything was launched."""
    if fp_cold is not None:
        cold_count, hot_count = fp_cold, fp_hot
    else:
        cm = getattr(layer, "_exl3_cold_mask_dec", None)   # cache v2: VRAM-cached experts are hot for decode
        if cm is None:
            cm = layer._exl3_cold_mask
        cold_count = torch.where(cm, standard_count, -standard_count)
        hot_count = -cold_count
    if not (xh.dtype == torch.float16 and xh.is_contiguous() and out.dtype == torch.float32 and out.is_contiguous()
            and token_sorted.dtype == torch.long and token_sorted.is_contiguous() and weight_sorted.dtype == torch.float16
            and weight_sorted.is_contiguous() and cold_count.dtype == torch.long and cold_count.is_contiguous()
            and 0 < token_sorted.numel() <= _CPU_RT.max_rows and cold_count.numel() <= 512):
        return False
    import exllamav3_ext
    dev = x2d.device
    side = _EXL3_SIDE_STREAMS.get(dev)
    if side is None:
        side = _EXL3_SIDE_STREAMS[dev] = torch.cuda.Stream(dev)
    nsm = _EXL3_SIDE_STREAMS.get(("nsm", dev))
    if nsm is None:
        nsm = _EXL3_SIDE_STREAMS[("nsm", dev)] = torch.cuda.get_device_properties(dev).multi_processor_count
    main = torch.cuda.current_stream(dev)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        rc = _CPU_RT.enqueue(side, layer._exl3_cpu_slot, xh, cold_count, token_sorted, weight_sorted, out, limit)
    if rc == -2:
        main.wait_stream(side)
        return False           # arguments rejected before anything was enqueued
    if rc != 0:
        raise RuntimeError(f"EXL3 CPU host experts: enqueue failed ({rc}): {_CPU_RT.G.cpg_last_error().decode()}")
    logger.info_once("EXL3 CPU host experts ACTIVE for decode-sized calls (<= %d tokens; side stream publish/%s)"
                     % (_CPU_MAX_T, "spin-wait combine" if _CPU_RT.wait_mode else "wait/combine"))
    la = list(args)
    la[2] = hot_count
    budget = getattr(exllamav3_ext, "xmoe_set_sm_budget", None)
    if budget is not None and 0 < _CPU_RESERVE_SMS < nsm:
        budget(nsm - _CPU_RESERVE_SMS)   # SMs left free for the publish / combine kernels
    try:
        fn(*la, n_active_host) if n_active_host is not None else fn(*la)
    finally:
        if budget is not None:
            budget(0)
    main.wait_stream(side)
    return True


class _CpuPrefill:
    """EXL3_CPU_EXPERTS_PREFILL=1: the prefill job type of one rank's CPU runtime -- pinned + mapped mailbox (cpuexp_pf.h),
    lazily allocated VRAM staging (EXL3_CPU_PF_MAX_ROWS x hidden fp16 + tokens + weights), launch struct, counters."""

    def __init__(self, owner, dev, tp_rank: int, H: int):
        import numpy as np
        CR, L, G, C = owner.CR, owner.L, owner.G, owner.C
        if not hasattr(L, "cert_pf_attach") or not hasattr(G, "cpg_pf_pre"):
            raise RuntimeError(f"{_CPU_LIB}: libraries without the prefill job type (run cpuexp/build.sh)")
        rc = G.cpg_pf_init(int(dev.index if dev.index is not None else torch.cuda.current_device()))
        if rc != 0:
            raise RuntimeError(f"cpg_pf_init failed: {G.cpg_pf_last_error().decode()}")
        self.np, self.CR, self.G, self.C, self.owner, self.dev, self.H = np, CR, G, C, owner, dev, H
        self.max_R, self.max_m = _CPU_PF_MAX_ROWS, max(1, FAT_EXPERT_THRESHOLD)
        nbytes = int(L.cert_pf_mbox_bytes(H, self.max_R))
        dptr = C.c_uint64(0)
        host = G.cpg_mbox_alloc(nbytes, C.byref(dptr))
        if not host:
            raise RuntimeError(f"cpg_mbox_alloc (prefill) failed: {G.cpg_last_error().decode()}")
        owner.rt.attach_pf(self.max_R, self.max_m, mbox_host=int(host), mbox_bytes=nbytes,
                           wd_run_ns=_cpu_env_int("EXL3_CPU_EXPERTS_WD_PF_RUN_MS", 3000) * 1_000_000)
        off = owner.rt.pf_off
        mb = np.ctypeslib.as_array((C.c_uint8 * nbytes).from_address(int(host)))
        self.hdr = mb[off["hdr"]:off["hdr"] + 4 * CR.PF_HDR_JOBS_WORD + 16 * CR.PF_MAX_JOBS].view(np.uint32)
        self.hdrf = self.hdr.view(np.float32)
        self.jobs = self.hdr[CR.PF_HDR_JOBS_WORD:].view(np.int32).reshape(CR.PF_MAX_JOBS, 4)
        self.ready = mb[off["ready"]:off["ready"] + 4].view(np.uint32)
        a = CR.CpgPfLaunch()
        a.mb_x, a.mb_w, a.mb_res = int(host) + off["x"], int(host) + off["w"], int(host) + off["res"]
        a.ready_dev, a.done_dev = int(dptr.value) + off["ready"], int(dptr.value) + off["done"]
        a.H = H
        self.launch = a
        self.stage = None
        self.seq = 0
        self.n = dict.fromkeys(("calls", "cpu_exp", "cpu_rows", "side_exp", "side_rows", "overflow_exp", "fat_exp", "cached_do",
                                "dec_degraded", "dec_busy", "dec_none", "prev_errors"), 0)
        self.rank0 = tp_rank == 0
        logger.info("EXL3 CPU host experts: prefill job type ON (rank %d): mailbox %.1f MiB pinned, <= %d CPU routes / %d rows per "
                    "expert per call, hybrid split above %d rows + the %d busiest, fat path %s the join, cached host experts %s, "
                    "decode-sized path <= %d tokens (above: this path)", tp_rank, nbytes / 2**20, self.max_R, self.max_m, _CPU_PF_HYB, _CPU_PF_GPU_TOP,
                    "before" if _FAT_BEFORE_JOIN else "after", "on decode-once" if _CPU_PF_CACHED_DO else "on the PCIe kernel", _CPU_MAX_T)

    def staging(self):
        if self.stage is None:   # x rows (then the partials) + token / weight per CPU route: max_R x (2 H + 12) bytes of VRAM
            self.stage = (torch.empty(self.max_R, self.H, dtype=torch.float16, device=self.dev),
                          torch.empty(self.max_R, dtype=torch.long, device=self.dev),
                          torch.empty(self.max_R, dtype=torch.float32, device=self.dev))
        return self.stage

    def log(self):
        n, st = self.n, self.owner.rt.pf_stats()
        c = max(1, n["calls"])
        logger.info("EXL3 CPU prefill: %d calls | per call: CPU %.1f experts %.0f routes, hybrid/overflow %.1f experts (%.0f routes, "
                    "overflow %.2f), fat %.2f, cached->decode-once %.1f | declined: degraded %d busy %d no-CPU-work %d | CPU job mean "
                    "%.2f ms max %.2f ms, rescues %d, errors %d", n["calls"], n["cpu_exp"] / c, n["cpu_rows"] / c, n["side_exp"] / c,
                    n["side_rows"] / c, n["overflow_exp"] / c, n["fat_exp"] / c, n["cached_do"] / c, n["dec_degraded"], n["dec_busy"],
                    n["dec_none"], st["busy_ns"] / max(1, st["jobs"] + st["rescues"]) / 1e6, st["max_ns"] / 1e6, st["rescues"],
                    st["errors"])


def _cpu_pf_plan(np, c, is_cold, cached, do_on, n_routes, max_R, max_m, max_jobs, hyb=None, thr=None, do_cold_fat=None, gpu_top=None):
    """Host-side expert assignment of one prefill MoE call (pure numpy; integrate-pf/test_pf_plan.py checks it).
    c[n_exp] routes per local expert, is_cold / cached [n_exp] bool, n_routes = tokens * topk (incl. invalid routes).
    Classes: do (decode-once, or the fused hot launch without it), fat (fat path), cpu, side (PCIe group kernel: hybrid + overflow).
    The 'standard' route order = routes sorted by local expert after the do (decode-once only) and fat routes were moved to the
    sentinel n_exp: sc_full[n_exp + 1] its counts, pos[R] = the CPU routes' positions in it (job order = expert ascending, rows
    row0 / m per CPU expert), side_cnt / hot_cnt = signed counts for the fused kernel (negative = skip, keep the offsets)."""
    thr = FAT_EXPERT_THRESHOLD if thr is None else thr
    hyb = _CPU_PF_HYB if hyb is None else hyb
    dcf = _DO_COLD_FAT if do_cold_fat is None else do_cold_fat
    top = _CPU_PF_GPU_TOP if gpu_top is None else gpu_top
    n_exp = c.shape[0]
    routed = c > 0
    vram = ~is_cold | cached
    if do_on:                                    # decode-once: every VRAM expert, any row count
        thr_c = dcf if dcf > 0 else thr          # host experts above it -> fat path (as the split launch)
        do_cls = vram & routed
        fat_cls = is_cold & ~cached & (c > thr_c)
    else:                                        # fused kernel: <= fat threshold; anything above -> fat path
        thr_c = thr
        do_cls = vram & routed & (c <= thr)
        fat_cls = c > thr
    cand = is_cold & ~cached & routed & (c <= thr_c)
    cpu = cand & (c <= min(hyb, max_m))
    if top > 0 and cpu.any():                    # hybrid by count: the `top` busiest CPU experts -> PCIe group kernel
        idx = np.nonzero(cpu)[0]
        cpu[idx[np.argsort(-c[idx], kind="stable")[:top]]] = False
    n_over = 0
    if int(c[cpu].sum()) > max_R or int(cpu.sum()) > max_jobs:   # route budget: the busiest overflow to the PCIe kernel
        idx = np.nonzero(cpu)[0]
        o = idx[np.argsort(c[idx], kind="stable")]
        keep = o[np.cumsum(c[o]) <= max_R][:max_jobs]
        n_over = int(cpu.sum()) - len(keep)
        cpu = np.zeros_like(cpu)
        cpu[keep] = True
    if not cpu.any():
        return None
    side_m = cand & ~cpu
    masked = (do_cls | fat_cls) if do_on else fat_cls
    sc = np.where(masked, 0, c)
    sc_full = np.append(sc, n_routes - int(sc.sum())).astype(np.int64)
    offs = np.cumsum(sc_full) - sc_full
    cpu_e = np.nonzero(cpu)[0]
    m = c[cpu_e]
    R = int(m.sum())
    row0 = np.cumsum(m) - m
    pos = np.repeat(offs[cpu_e] - row0, m) + np.arange(R, dtype=np.int64)
    code = np.zeros(n_exp + 1, dtype=np.int64)
    code[:n_exp][do_cls] = 1
    code[:n_exp][fat_cls] = 2
    return {"do": do_cls, "fat": fat_cls, "cpu": cpu, "side": side_m, "side_any": bool(side_m.any()), "cpu_e": cpu_e, "m": m,
            "R": R, "row0": row0, "pos": pos, "sc_full": sc_full, "code": code, "n_over": n_over, "thr": thr,
            "side_cnt": np.where(np.append(side_m, True), sc_full, -sc_full),   # sentinel positive = the cold-launch convention
            "hot_cnt": np.where(np.append(do_cls, False), sc_full, -sc_full)}


def _cpu_pf_moe(layer, x2d, xh, out, local, flat_token, flat_weight, counts, do_cfg, do_on, temps, ptrs, limit):
    """EXL3_CPU_EXPERTS_PREFILL=1: one eager prefill MoE layer with the host-RAM experts on the CPU pool (see _CPU_PF).
    Returns `out`, or None when declined before anything was launched (the split launch below then runs unchanged)."""
    rt = _CPU_RT
    pf = rt.pf if rt is not None else None
    slot = getattr(layer, "_exl3_cpu_slot", None)
    if pf is None or slot is None or _EXL3_HOST_DMA or torch.cuda.is_current_stream_capturing():
        return None
    if (do_on and do_cfg[5]) or (not do_on and not _CPU_PF_NODO):
        return None                              # decode-once already takes the host experts (EXL3_DO_COLD) / opted out
    np = pf.np
    if rt.rt.degraded():                         # the watchdog is serving single-threaded: keep prefill on the PCIe path
        pf.n["dec_degraded"] += 1
        return None
    ch = counts.tolist(); out, xh = (out, xh) if out is not None else _n108_mk(x2d); _N108_PEND and _n108_after_sync()  # routing sync; n108 ZL/SL/SA fill the host gap
    if int(pf.hdr[6]) != (pf.seq & 0xFFFFFFFF) or int(pf.ready[0]) != 0:
        pf.n["dec_busy"] += 1                    # previous prefill job not finished: never overwrite its table
        getattr(logger, "warning_once", logger.warning)("EXL3 CPU prefill: previous job unfinished (seq %d, done_seq %d, ready %d); "
                                                        "PCIe path for this call" % (pf.seq, int(pf.hdr[6]), int(pf.ready[0])))
        return None
    if pf.seq and int(pf.hdr[5]) != 0:
        pf.n["prev_errors"] += 1
        if pf.n["prev_errors"] <= 8:
            logger.warning("EXL3 CPU prefill: job seq %d was rejected by the runtime (status %d) -- its CPU routes added zeros",
                           pf.seq, int(pf.hdr[5]))
    tokens = int(x2d.shape[0])
    n_exp = len(ch)
    meta = getattr(layer, "_exl3_pf_meta", None)
    if meta is None:
        is_cold = np.zeros(n_exp, dtype=bool)
        is_cold[np.asarray(layer._exl3_host13.cold, dtype=np.int64)] = True
        same_k = int(getattr(layer, "_exl3_cold_k", layer._exl3_k)) == int(layer._exl3_k)
        meta = layer._exl3_pf_meta = (is_cold, same_k)
    is_cold, same_k = meta
    c = np.asarray(ch, dtype=np.int64)
    li = getattr(layer, "_exl3_hc_row", None)
    if _HC is not None and li is not None and _CPU_PF_CACHED_DO and same_k:
        cached = _HC.cmask[li, :n_exp] & is_cold          # copies landed + pointer tables at the VRAM slots (stream order)
    else:
        cached = np.zeros(n_exp, dtype=bool)
    topk = int(local.numel()) // tokens
    P = _cpu_pf_plan(np, c, is_cold, cached, do_on, tokens * topk, pf.max_R, pf.max_m, pf.CR.PF_MAX_JOBS, gpu_top=(_CPU_PF_TOP_HI if (_CPU_PF_TOP_HI > 0 and _CPU_PF_TOP_HI_MIN <= tokens <= _CPU_PF_TOP_SMALL_MAX) else _CPU_PF_TOP_SMALL if (_CPU_PF_TOP_SMALL > 0 and _CPU_PF_TOP_SMALL_MIN <= tokens <= _CPU_PF_TOP_SMALL_MAX) else None))
    if P is None:
        pf.n["dec_none"] += 1
        return None
    do_cls, fat_cls, side_m, cached, routed = P["do"], P["fat"], P["side"], cached, c > 0
    side_any, cpu_e, m, R, row0, n_over, thr = P["side_any"], P["cpu_e"], P["m"], P["R"], P["row0"], P["n_over"], P["thr"]
    import exllamav3_ext
    dev = x2d.device
    parts = [P["code"]]
    if side_any:
        parts.append(P["side_cnt"])
    if not do_on:
        parts.append(P["hot_cnt"])
    parts.append(P["pos"])
    dbuf = torch.from_numpy(np.concatenate(parts).astype(np.int64)).pin_memory().to(dev, non_blocking=True)
    n1 = n_exp + 1
    code_d, o_ = dbuf[:n1], n1
    side_d = hot_d = None
    if side_any:
        side_d, o_ = dbuf[o_:o_ + n1], o_ + n1
    if not do_on:
        hot_d, o_ = dbuf[o_:o_ + n1], o_ + n1
    pos_d = dbuf[o_:o_ + R]
    rcode = code_d.index_select(0, local)
    standard_local = local.masked_fill((rcode != 0) if do_on else (rcode == 2), n_exp)
    order = standard_local.argsort()
    token_sorted = flat_token[order]
    weight_sorted = flat_weight[order]
    # job table (host stores; read by the CPU only after the GPU raised ready behind this layer's D2H copies)
    pf.seq += 1
    n_j = len(cpu_e)
    pf.jobs[:n_j, 0] = cpu_e
    pf.jobs[:n_j, 1] = row0
    pf.jobs[:n_j, 2] = m
    lim_f = float(limit) if (limit is not None and limit > 0) else 0.0
    pf.hdr[0], pf.hdr[1], pf.hdr[2], pf.hdr[3] = slot, n_j, R, pf.seq & 0xFFFFFFFF
    pf.hdrf[4] = lim_f
    stage = pf.staging()
    a = pf.launch
    a.xh, a.tok_sorted, a.w_sorted, a.pos = xh.data_ptr(), token_sorted.data_ptr(), weight_sorted.data_ptr(), pos_d.data_ptr()
    a.stage_x, a.stage_tok, a.stage_w, a.out = stage[0].data_ptr(), stage[1].data_ptr(), stage[2].data_ptr(), out.data_ptr()
    a.R, a.T, a.N = R, tokens, int(token_sorted.numel())
    side = _EXL3_SIDE_STREAMS.get(dev)
    if side is None:
        side = _EXL3_SIDE_STREAMS[dev] = torch.cuda.Stream(dev)
    nsm = _EXL3_SIDE_STREAMS.get(("nsm", dev))
    if nsm is None:
        nsm = _EXL3_SIDE_STREAMS[("nsm", dev)] = torch.cuda.get_device_properties(dev).multi_processor_count
    main = torch.cuda.current_stream(dev)
    fn = exllamav3_ext.exl3_moe
    n_active_host = -1 if _exl3_moe_accepts_num_active(fn) else None
    k = int(getattr(layer, "_exl3_k", 4))
    ck = int(getattr(layer, "_exl3_cold_k", k))
    flags = getattr(layer, "_exl3_codebook_flags", (True, False, True, False, True, False))

    def margs(count, tmp, kk):
        return [xh, out, count, token_sorted, weight_sorted, tmp[0], tmp[1], tmp[2], tmp[3], MOE_ACT_SILU, kk, kk, kk,
                ptrs["gate_trellis"], ptrs["gate_suh"], ptrs["gate_svh"], ptrs["up_trellis"], ptrs["up_suh"], ptrs["up_svh"],
                ptrs["down_trellis"], ptrs["down_suh"], ptrs["down_svh"], *flags, lim_f]

    def launch(la):
        fn(*la, n_active_host) if n_active_host is not None else fn(*la)

    budget = getattr(exllamav3_ext, "xmoe_set_sm_budget", None)
    lock_slot = getattr(exllamav3_ext, "xmoe_set_lock_slot", None)
    force = getattr(exllamav3_ext, "xmoe_set_force_group", None)
    conc = int(temps[0].shape[0])
    ovl = _EXL3_OVERLAP_PREFILL
    g_cold = ovl // 8
    side_overlap = side_any and 0 < g_cold < conc and budget is not None and lock_slot is not None and force is not None
    g_hot = conc - g_cold if side_overlap else conc
    side.wait_stream(main)
    with torch.cuda.stream(side):
        rc = pf.G.cpg_pf_pre(pf.C.c_void_p(side.cuda_stream), pf.C.byref(a))
        if rc != 0:
            pf.seq -= 1   # no ready flag was raised: the runtime never sees this job (keeps done_seq == seq for the next call)
            raise RuntimeError(f"EXL3 CPU prefill: cpg_pf_pre failed ({rc}): {pf.G.cpg_pf_last_error().decode()}")
        if side_overlap:   # hybrid / overflow host experts: the PCIe group kernel, concurrent with the CPU leg
            lc = margs(side_d, [t[g_hot:] for t in temps], ck)
            gw = getattr(exllamav3_ext, "xmoe_set_group_width", None) if _EXL3_OVERLAP_GROUP else None
            lock_slot(1); budget(ovl); force(1)
            if gw is not None:
                gw(_EXL3_OVERLAP_GROUP)
            try:
                launch(lc)
            finally:
                if gw is not None:
                    gw(0)
                force(0); budget(0); lock_slot(0)
        rc = pf.G.cpg_pf_post(pf.C.c_void_p(side.cuda_stream), pf.C.byref(a))
        if rc != 0:
            raise RuntimeError(f"EXL3 CPU prefill: cpg_pf_post failed ({rc}): {pf.G.cpg_pf_last_error().decode()}")
    tmp_hot = [t[:g_hot] for t in temps]
    if do_on:
        cfg2 = (do_cfg[0], do_cfg[1], [int(e) for e in np.nonzero(do_cls)[0]], None, None, False, None)
        _apply_do(layer, cfg2, xh, out, local, rcode == 1, flat_token, flat_weight, ch, [t.view(-1, t.shape[-1]) for t in tmp_hot], limit)
    elif do_cls.any():
        la = margs(hot_d, tmp_hot, k)
        res_sms = ovl if side_overlap else _CPU_RESERVE_SMS   # SMs left for the side stream (group kernel / gather / combine)
        if budget is not None and 0 < res_sms < nsm:
            budget(nsm - res_sms)
        try:
            launch(la)
        finally:
            if budget is not None:
                budget(0)
    if side_any and not side_overlap:            # no SM split configured: hybrid experts serially on the main stream
        lc = margs(side_d, temps, ck)
        if force is not None:
            force(1)
        try:
            launch(lc)
        finally:
            if force is not None:
                force(0)
    nfat = int(fat_cls.sum())
    if nfat:                                     # fat path BEFORE the join: its PCIe reconstructs overlap the CPU leg
        fat_order = local.argsort()
        skip = {int(e) for e in np.nonzero((c > thr) & ~fat_cls)[0]}   # > thr but not fat class: decode-once / side kernel
        apply_exl3_batched_fat(xh, flat_token[fat_order], flat_weight[fat_order], ch, layer._exl3_inners, limit, thr, out,
                               use_kernel=_fat_kernel_available(), skip=skip or None)
    main.wait_stream(side)
    n = pf.n
    n["calls"] += 1; n["cpu_exp"] += n_j; n["cpu_rows"] += R; n["overflow_exp"] += n_over; n["fat_exp"] += nfat
    if side_any:
        n["side_exp"] += int(side_m.sum()); n["side_rows"] += int(c[side_m].sum())
    if do_on:
        n["cached_do"] += int((cached & routed).sum())
    logger.info_once("EXL3 CPU host experts ACTIVE for prefill (> %d tokens: GEMM-path CPU kernel, %s for the VRAM experts)"
                     % (_CPU_PF_MIN_TOKENS - 1, "decode-once" if do_on else "fused kernel"))
    if _CPU_PF_LOG and pf.rank0 and n["calls"] % _CPU_PF_LOG == 0:
        pf.log()
    return out



def apply_exl3_experts(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    layer: torch.nn.Module,
    *,
    limit: float | None = None,
    fused: bool | None = None,
) -> torch.Tensor:
    """Shipped routed-expert apply. `fused=None` honors EXL3_FUSED_MOE."""
    if _EXL3_PREFILL_SYNC:
        _prefill_sync(int(x.numel() // x.shape[-1]))
    inners = getattr(layer, "_exl3_inners", None)
    if not inners:
        raise RuntimeError("EXL3 experts were not built after weight load")
    tokens, hidden = x.shape[-2], x.shape[-1]
    x2d = x.reshape(tokens, hidden)
    expert_map = pin_exl3_expert_map(layer, x2d.device)
    _ids_raw = topk_ids.reshape(tokens, -1)
    _fast_ids = (_EXL3_PREP_IO and _EXL3_FUSED_PREP and expert_map is None and 0 < tokens <= min(64, FAT_EXPERT_THRESHOLD)
                 and not _EXL3_EXPERT_STATS and get_moe_kernel_backend() != "native" and fused is not False)
    ids = _ids_raw if _fast_ids else _ids_raw.to(torch.long)
    weights = topk_weights.reshape(tokens, -1)
    if _EXL3_EXPERT_STATS:
        _expert_stats_count(layer, ids, tokens)
    if _HC is not None and tokens <= 64:
        _HC.count(layer, ids)

    # Native p2b is a decode-only path.  It is selected explicitly with
    # ``native`` or automatically when the optional extension is installed;
    # unsupported shapes and launch failures fall through to the established
    # ExLlamaV3/Python implementations below.
    backend = get_moe_kernel_backend()
    if backend == "native" and (fused is not False):
        try:
            native_out = _apply_native_fused_moe(
                x2d, ids, weights, layer, inners, expert_map, limit
            )
        except Exception as exc:
            native_out = None
            layer._exl3_native_error = repr(exc)
            getattr(logger, "warning_once", logger.warning)(
                "Native EXL3 MoE dispatch failed; falling back to %s: %s",
                "ExLlamaV3" if _exllamav3_moe_available() else "Python loop",
                exc,
            )
        if native_out is not None:
            layer._exl3_last_apply = "native"
            return native_out.to(dtype=x.dtype)

    have_ptrs = bool(getattr(layer, "_exl3_ptrs", None))
    if fused is True and not have_ptrs:
        raise RuntimeError("EXL3 fused apply requested but pointer tables are missing")
    use_fused = (fused_moe_enabled() if fused is None else bool(fused)) and have_ptrs
    if use_fused:
        try:
            import exllamav3_ext

            use_fused = hasattr(exllamav3_ext, "exl3_moe")
        except Exception:
            use_fused = False
    if use_fused:
        out = apply_exl3_fused_moe(x2d, ids, weights, layer, inners, expert_map, limit)
        layer._exl3_last_apply = "fused"
    else:
        out = apply_exl3_python_loop(x2d, ids if ids.dtype == torch.long else ids.long(), weights, inners, expert_map, limit)
        layer._exl3_last_apply = "loop"
    return out if _n108_keep32(out, x) else _n108_cast(out, x)


def _suffix_from_mapped_name(weight_name: str) -> str:
    tail = weight_name.rsplit(".", 1)[-1]
    for suffix in EXL3_SUFFIXES:
        if tail == suffix or tail.endswith("_" + suffix):
            return suffix
    raise ValueError(f"not an EXL3 packed name: {weight_name}")


def _exl3_pad128(n: int) -> int:
    """EXL3 stores matrices padded to multiples of 128 on both dims."""
    return (int(n) + 127) // 128 * 128


def _prefix_has_suffix(prefix: str, suffix: str) -> bool:
    """Module-path suffix match: "self_attn.o_proj" matches
    "model.layers.3.self_attn.o_proj" but not "...cross_attn.o_proj_x"."""
    return prefix == suffix or prefix.endswith("." + suffix)


@register_quantization_config("exl3")
class Exl3Config(QuantizationConfig):
    """Routed-experts-only EXL3/MCG. Dense / shared / attention stay native."""

    def __init__(
        self,
        bits: int = 4,
        codebook: str = "mcg",
        scope: str = "glm53_routed_experts_only",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.bits = int(bits)
        self.codebook = str(codebook)
        self.scope = str(scope)
        # Optional per-layer override, e.g. {"42": 3, "27": 3}. Layers absent
        # from the map use `bits`. This is how a mixed-K checkpoint (K2 base
        # with K3 delta layers) declares itself; the trellis tensors for those
        # layers are shaped for their own K and would fail the load shape
        # check under the base K.
        raw_layer_bits = kwargs.pop("layer_bits", None) or {}
        self.layer_bits: dict[int, int] = {
            int(k): int(v) for k, v in dict(raw_layer_bits).items()
        }
        for layer_idx, layer_k in self.layer_bits.items():
            if layer_k not in (2, 3, 4, 5, 6):
                raise ValueError(
                    f"unsupported EXL3 bits={layer_k} for layer {layer_idx}"
                )
        # Non-routed dense linear config: optional {"modules": [...], "bits": K, "layer_bits": {...},
        # "codebook": "mcg"|"mul1", "layers": {prefix: {"bits": K, "bf16_shards": [...]}, ...}}
        raw_nr_exl3 = kwargs.pop("non_routed_exl3", None) or {}
        self.non_routed_exl3: dict[str, Any] = dict(raw_nr_exl3) if raw_nr_exl3 else {}
        # Validate non-routed bits if present
        nr_bits = self.non_routed_exl3.get("bits")
        if nr_bits is not None and nr_bits not in (2, 3, 4, 5, 6):
            raise ValueError(f"unsupported non_routed_exl3 bits={nr_bits}")
        nr_layer_bits = self.non_routed_exl3.get("layer_bits", {})
        for suffix, k in (nr_layer_bits or {}).items():
            if k not in (2, 3, 4, 5, 6):
                raise ValueError(
                    f"unsupported non_routed_exl3 bits={k} for suffix {suffix}"
                )
        # Validate non-routed layers dict: each value is {"bits": K[, "bf16_shards": [...]]}
        nr_layers = self.non_routed_exl3.get("layers", {})
        for prefix, layer_cfg in (nr_layers or {}).items():
            if not isinstance(layer_cfg, dict):
                raise ValueError(
                    f"non_routed_exl3 layers[{prefix}] must be a dict, got {type(layer_cfg)}"
                )
            layer_bits = layer_cfg.get("bits")
            if layer_bits is not None and layer_bits not in (2, 3, 4, 5, 6):
                raise ValueError(
                    f"unsupported non_routed_exl3 layers[{prefix}] bits={layer_bits}"
                )
        # Validate non-routed codebook
        nr_codebook = self.non_routed_exl3.get("codebook", "mcg")
        if nr_codebook not in ("mcg", "mul1"):
            raise ValueError(
                f"unsupported non_routed_exl3 codebook={nr_codebook!r}; must be 'mcg' or 'mul1'"
            )
        # Optional row-wise trellis embedding table in exllamav3's n-gram format
        # (Qwen3.8-Flash-Next PLE), e.g. {"bits": 5, "num_shards": 128,
        # "rows_per_shard": 2500012, "num_heads": 16, "modules": ["ngram_embedding"]}.
        raw_ngram = kwargs.pop("ngram_embedding", None) or {}
        self.ngram_embedding: dict[str, Any] = dict(raw_ngram) if raw_ngram else {}
        if self.ngram_embedding:
            for key in ("bits", "num_shards", "rows_per_shard", "num_heads"):
                if int(self.ngram_embedding.get(key, 0) or 0) <= 0:
                    raise ValueError(f"ngram_embedding.{key} must be a positive integer")
            if int(self.ngram_embedding["bits"]) not in range(1, 9):
                raise ValueError(
                    f"unsupported ngram_embedding bits={self.ngram_embedding['bits']}"
                )
        self.raw_config = dict(kwargs)
        if self.codebook not in ("mcg", "mul1"):
            raise ValueError(
                f"unsupported codebook={self.codebook!r}; must be 'mcg' or 'mul1'"
            )
        if self.bits not in (2, 3, 4, 5, 6):
            raise ValueError(f"unsupported EXL3 bits={self.bits}")


    def _mtp_expert_method(self, layer, prefix):
        """Quant method for draft/MTP experts, which stay in the base format.

        These are the model's own experts, fp4 for DSV4: packed weights with
        E8M0 block scales, which vLLM loads by looking up w13_weight_scale. The
        non-routed delegate describes fp8 block quantization for the attention
        and dense layers and creates w13_weight_scale_inv instead, so it cannot
        serve these. Prefer MXFP4, whose MoE method creates the expected names,
        and keep the non-routed delegate as the fallback for packs that are not
        fp4. Returns (method, description).
        """
        if str(getattr(self, "mtp_expert_dtype", "fp4")) == "fp4":
            try:
                from vllm.model_executor.layers.quantization.mxfp4 import (
                    Mxfp4Config,
                )

                method = Mxfp4Config().get_quant_method(layer, prefix)
                if method is not None:
                    return method, "mxfp4"
            except Exception as exc:  # pragma: no cover - depends on vLLM build
                if os.environ.get("VLLM_EXL3_LOG_MOE_ROUTING"):
                    print(f"[exl3-routing] mxfp4 delegate unusable: {exc}", flush=True)
        delegate = self._non_routed_delegate()
        if delegate is not None:
            method = delegate.get_quant_method(layer, prefix)
            if method is not None:
                return method, "non_routed"
        return None, "none"

    def get_name(self) -> str:
        return "exl3"

    _LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")

    def bits_for_prefix(self, prefix: str) -> int:
        """Per-layer K: `layer_bits` entry for this layer, else the base K."""
        if not self.layer_bits:
            return self.bits
        m = self._LAYER_RE.search(prefix or "")
        if m is None:
            return self.bits
        return self.layer_bits.get(int(m.group(1)), self.bits)

    def _matches_non_routed_exl3(self, prefix: str) -> bool:
        """Check if prefix matches non_routed_exl3: either layers dict keys or modules list."""
        if not self.non_routed_exl3:
            return False
        # Check if prefix is a key in the layers dict
        layers = self.non_routed_exl3.get("layers", {})
        if layers and prefix in layers:
            return True
        # Fall back to suffix matching on modules list
        modules = self.non_routed_exl3.get("modules", [])
        if not modules:
            return False
        return any(_prefix_has_suffix(prefix, m) for m in modules)

    def _bits_for_non_routed(self, prefix: str) -> int:
        """Get K bits for non_routed_exl3 layer, checking layers dict first, then suffix form."""
        if not self.non_routed_exl3:
            return self.bits
        # Check layers dict first
        layers = self.non_routed_exl3.get("layers", {})
        if layers and prefix in layers:
            layer_cfg = layers[prefix]
            if "bits" in layer_cfg:
                return int(layer_cfg["bits"])
            return int(self.non_routed_exl3.get("bits", self.bits))
        # Fall back to suffix matching
        modules = self.non_routed_exl3.get("modules", [])
        matched_suffix = None
        for suffix in modules:
            if _prefix_has_suffix(prefix, suffix):
                matched_suffix = suffix
                break
        if matched_suffix is None:
            return self.bits
        # Check layer_bits override for this suffix
        layer_bits = self.non_routed_exl3.get("layer_bits", {})
        if matched_suffix in layer_bits:
            return int(layer_bits[matched_suffix])
        # Fall back to non_routed_exl3 bits or base bits
        return int(self.non_routed_exl3.get("bits", self.bits))

    def _bf16_shards_for(self, prefix: str) -> list[int]:
        """Get bf16 shard indices for a non_routed_exl3 layer from the layers dict."""
        if not self.non_routed_exl3:
            return []
        layers = self.non_routed_exl3.get("layers", {})
        if layers and prefix in layers:
            layer_cfg = layers[prefix]
            return list(layer_cfg.get("bf16_shards", []))
        return []

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        # LinearEXL3 uses CUDA >= Ampere; GB10 is SM121.
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return ["quantization_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Exl3Config":
        skip = {
            "bits",
            "codebook",
            "scope",
            "quant_method",
            # Some packs ship a large per-tensor ledger here; keep it off the config object.
            "tensor_storage",
            "non_routed_exl3",
            "non_routed_quantization",
            "mtp_experts",
            "mtp_experts_start_layer",
        }
        inst = cls(
            bits=int(config.get("bits", 4)),
            codebook=str(config.get("codebook", "mcg")),
            scope=str(config.get("scope", "glm53_routed_experts_only")),
            non_routed_exl3=config.get("non_routed_exl3"),
            **{k: v for k, v in config.items() if k not in skip},
        )
        # __init__ swallows unknown kwargs; stash the delegation dict explicitly.
        inst.non_routed_quantization = config.get("non_routed_quantization")
        # "bf16_as_stored": dense linears are BF16 tensors; never delegate them
        # (the delegate still serves source-format MTP experts).
        inst.non_routed_dtype_policy = str(config.get("non_routed_dtype_policy", ""))
        # Mixed-format packs: draft/MTP blocks appended past the main stack can
        # keep their experts in the source format (e.g. MXFP4). Declare
        # mtp_experts: "source" plus mtp_experts_start_layer: <first draft
        # layer index>; those layers delegate to non_routed_quantization.
        inst.mtp_experts = str(config.get("mtp_experts", "exl3"))
        inst.mtp_experts_start_layer = config.get("mtp_experts_start_layer")
        return inst

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> str | None:
        method = str((hf_quant_cfg or {}).get("quant_method", "")).lower()
        if method == "exl3":
            return "exl3"
        return None

    def _ngram_embedding_spec(self, prefix: str) -> dict[str, Any] | None:
        """The n-gram table spec if ``prefix`` names one of its modules, else None."""
        spec = getattr(self, "ngram_embedding", None) or {}
        if not spec:
            return None
        modules = list(spec.get("modules") or ["ngram_embedding"])
        for m in modules:
            if prefix == m or prefix.endswith("." + m):
                return spec
        return None

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

        if isinstance(layer, RoutedExperts):
            # Draft/MTP blocks construct with plain layers.N prefixes (the
            # mtp_block name appears only in parameter paths), so gate by
            # declared layer index, never by name.
            if getattr(self, "mtp_experts", "exl3") == "source":
                _start = getattr(self, "mtp_experts_start_layer", None)
                _lm = re.search(r"layers\.(\d+)\.", prefix)
                _by_index = bool(
                    _start is not None and _lm and int(_lm.group(1)) >= int(_start)
                )
                if _by_index:
                    dm, how = self._mtp_expert_method(layer, prefix)
                    if dm is not None:
                        if os.environ.get("VLLM_EXL3_LOG_MOE_ROUTING"):
                            print(
                                f"[exl3-routing] MoE {prefix} -> source via {how} "
                                f"(by_index={_by_index})",
                                flush=True,
                            )
                        return dm
            if os.environ.get("VLLM_EXL3_LOG_MOE_ROUTING"):
                print(f"[exl3-routing] MoE {prefix} -> exl3", flush=True)
            return Exl3MoEMethod(
                layer.moe_config, self, bits=self.bits_for_prefix(prefix)
            )
        if isinstance(layer, LinearBase):
            # Check if this LinearBase should use non_routed_exl3
            if self._matches_non_routed_exl3(prefix):
                bits = self._bits_for_non_routed(prefix)
                layer._exl3_prefix = prefix
                return Exl3LinearMethod(self, bits=bits)
            if getattr(self, "non_routed_dtype_policy", "") == "bf16_as_stored":
                return UnquantizedLinearMethod()
            d = self._non_routed_delegate()
            if d is not None:
                m = d.get_quant_method(layer, prefix)
                if m is not None:
                    return m
            return UnquantizedLinearMethod()
        # Embedding-family layers. vLLM only consults quant_config for these when
        # the model passes it (qwen4_exp needs quant_config= on ParallelLMHead and
        # on the PLE table). lm_head is an ordinary trellis linear; the PLE n-gram
        # table is the row-wise exllamav3 format served by Exl3EmbeddingMethod.
        try:
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                ParallelLMHead,
                VocabParallelEmbedding,
            )
        except ImportError:  # pragma: no cover
            return None
        if isinstance(layer, ParallelLMHead):
            if self._matches_non_routed_exl3(prefix):
                layer._exl3_prefix = prefix
                return Exl3LinearMethod(self, bits=self._bits_for_non_routed(prefix))
            return None
        if isinstance(layer, VocabParallelEmbedding):
            spec = self._ngram_embedding_spec(prefix)
            if spec is not None:
                layer._exl3_prefix = prefix
                return Exl3EmbeddingMethod(self, spec)
            return None
        return None

    def _non_routed_delegate(self):
        # Packs that keep non-routed weights in the official source format
        # (e.g. DeepSeek block-FP8) declare it under
        # ``quantization_config.non_routed_quantization``; delegate those
        # layers to the matching quant method so arch-specific fp8 forward
        # paths get real scale tensors. Absent key = unquantized (GLM).
        if not hasattr(self, "_nr_delegate_cached"):
            self._nr_delegate_cached = None
            nrq = getattr(self, "non_routed_quantization", None)
            if isinstance(nrq, dict) and nrq.get("quant_method"):
                from vllm.model_executor.layers.quantization import (
                    get_quantization_config,
                )
                name = str(nrq["quant_method"])
                try:
                    cls = get_quantization_config(name)
                except Exception as exc:
                    raise RuntimeError(
                        "Unable to load declared non_routed_quantization delegate "
                        f"quant_method={name!r} config={nrq!r}"
                    ) from exc
                if cls is None:
                    raise ValueError(
                        "Declared non_routed_quantization delegate is unavailable: "
                        f"quant_method={name!r} config={nrq!r}"
                    )
                try:
                    self._nr_delegate_cached = cls.from_config(dict(nrq))
                except Exception as exc:
                    raise ValueError(
                        "Invalid declared non_routed_quantization delegate "
                        f"quant_method={name!r} config={nrq!r}"
                    ) from exc
        return self._nr_delegate_cached


# Mirrors the checkpoint-name resolution of vLLM's RoutedExperts.load_weights
# (vllm-project/vllm, Apache-2.0); see THIRD_PARTY_NOTICES.md.
def _exl3_routed_experts_loader(layer: torch.nn.Module):
    """Per-expert ``load_weights`` for a RoutedExperts layer holding EXL3 tensors.

    Mirrors vLLM's ``RoutedExperts.load_weights`` name resolution but never takes its
    fused (3-D) branch: an EXL3 checkpoint always stores one tensor per expert.
    """

    def load_weights(weights):
        try:
            mapping = layer.get_expert_mapping(include_fused=True)
        except TypeError:
            mapping = layer.get_expert_mapping()
        layer_name = str(getattr(layer, "layer_name", ""))
        for expert_name, loaded_weight in weights:
            qual_name = f"{layer_name}.{expert_name}" if layer_name else expert_name
            for param_name, weight_name, expert_id, shard_id in mapping:
                if weight_name not in qual_name:
                    continue
                full_name = qual_name.replace(weight_name, param_name)
                local_name = full_name.removeprefix(f"{layer_name}.")
                param = getattr(layer, local_name, None)
                if param is None:
                    if local_name.endswith(("w13_bias", "w2_bias")):
                        break
                    raise AttributeError(
                        f"EXL3 routed experts {layer_name!r} has no parameter "
                        f"{local_name!r} for checkpoint weight {qual_name!r}"
                    )
                ok = param.weight_loader(
                    param=param,
                    loaded_weight=loaded_weight,
                    weight_name=full_name,
                    shard_id=shard_id,
                    expert_id=expert_id,
                    return_success=True,
                )
                if ok:
                    yield local_name
                break

    return load_weights


def _moe_marker_or_none(marker: torch.Tensor):
    """A codebook marker tensor if it was loaded (non-zero), else None."""
    return marker if int(marker.reshape(-1)[0].item()) != 0 else None


def _check_moe_codebook_markers(mcg: torch.Tensor, mul1: torch.Tensor, what: str) -> None:
    """Every expert tensor carries exactly one codebook marker with the known value."""
    mcg_v = mcg.reshape(-1)
    mul1_v = mul1.reshape(-1)
    mcg_set = mcg_v != 0
    mul1_set = mul1_v != 0
    if bool((mcg_set & mul1_set).any()):
        raise RuntimeError(f"EXL3 {what}: an expert tensor has both mcg and mul1 markers")
    if bool((~mcg_set & ~mul1_set).any()):
        raise RuntimeError(
            f"EXL3 {what}: an expert tensor has no codebook marker (mcg or mul1 never loaded)"
        )
    if bool((mcg_v[mcg_set] != MCG_MARKER_SIGNED_INT32).any()):
        raise RuntimeError(
            f"EXL3 {what}: mcg marker is not the MCG int32 {MCG_MARKER_SIGNED_INT32}; "
            "packed ABI mismatch"
        )
    if bool((mul1_v[mul1_set] != MUL1_MARKER_SIGNED_INT32).any()):
        raise RuntimeError(
            f"EXL3 {what}: mul1 marker is not the mul1 int32 {MUL1_MARKER_SIGNED_INT32}; "
            "packed ABI mismatch"
        )


# ---------------------------------------------------------------------------------------------------------------------
# host-expert project (2026-09-28): EXL3_HOST_EXPERTS=<plan.json> {layer_name: [cold expert ids]}. Hot experts live in
# a compact GPU tensor, cold experts in pinned host RAM exposed to CUDA as a zero-copy UVA alias, so every MoE path (fused
# kernel pointer tables, LinearEXL3 forward) reads them over PCIe without kernel changes. Only the trellis (the bulk) moves;
# suh/svh/mcg/mul1 stay stacked on the GPU.
_EXL3_HOST_PLAN_PATH = os.environ.get("EXL3_HOST_EXPERTS", "")
_EXL3_HOST_PLAN = None
# EXL3_HOST_COLD_PACK=<dir of a lower-bpw EXL3 pack of the same model>: cold (host) experts are loaded from that pack instead,
# at its bit width (e.g. hot 3 bpw from the served pack, cold 2 bpw from the 2.0 pack) -> fewer PCIe bytes per cold read.
_EXL3_HOST_COLD_PACK = os.environ.get("EXL3_HOST_COLD_PACK", "")
# EXL3_COLD_ON_GPU=1: keep the plan's cold experts in VRAM (at the cold pack's K) instead of pinned host RAM.
_EXL3_COLD_ON_GPU = os.environ.get("EXL3_COLD_ON_GPU", "0") == "1"


def _cold_pack_bits() -> int:
    import json as _json
    q = _json.load(open(os.path.join(_EXL3_HOST_COLD_PACK, "config.json")))["quantization_config"]
    return int(q.get("bits", 2))


def _host_plan_for(layer_name: str):
    global _EXL3_HOST_PLAN
    if not _EXL3_HOST_PLAN_PATH:
        return None
    if _EXL3_HOST_PLAN is None:
        import json
        _EXL3_HOST_PLAN = json.load(open(_EXL3_HOST_PLAN_PATH))
    cold = _EXL3_HOST_PLAN.get(layer_name)
    if cold is None:  # tolerate prefix differences (language_model.model.layers.N... vs model.layers.N...)
        for k, v in _EXL3_HOST_PLAN.items():
            if k.endswith(layer_name) or layer_name.endswith(k):
                cold = v
                break
    return sorted(set(int(e) for e in cold)) if cold else None


_COLD_INDEX = None


def _fill_cold_from_pack(layer, h13, h2) -> None:
    """Load cold experts (trellis + suh/svh) from the lower-bpw pack, TP-sharded like the served pack."""
    global _COLD_INDEX
    import json as _json, re as _re
    from safetensors import safe_open
    if _COLD_INDEX is None:
        _COLD_INDEX = _json.load(open(os.path.join(_EXL3_HOST_COLD_PACK, "model.safetensors.index.json")))["weight_map"]
    m = _re.search(r"layers\.(\d+)\.", str(getattr(layer, "layer_name", "")))
    if m is None:
        raise RuntimeError(f"cold pack: cannot parse layer index from {getattr(layer, 'layer_name', '?')}")
    L = int(m.group(1))
    tp_rank, tp_size = _resolve_tp_geometry(layer)
    handles = {}

    def get(name):
        f = _COLD_INDEX[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(_EXL3_HOST_COLD_PACK, f), "pt")
        return handles[f].get_tensor(name)

    # checkpoint naming: DS4.1 raw (layers.L.ffn.experts.E.w1/w3/w2) or HF-style (model.layers.L.mlp.experts.E.gate_proj/...)
    beam = any(".mlp.experts." in k for k in _COLD_INDEX)
    names = (("gate_proj", 0), ("up_proj", 1), "down_proj") if beam else (("w1", 0), ("w3", 1), "w2")
    for i, e in enumerate(h13.cold):
        base = f"model.layers.{L}.mlp.experts.{e}" if beam else f"layers.{L}.ffn.experts.{e}"
        for w, idx in names[:2]:
            h13.host[i, idx].copy_(shard_exl3_col(get(f"{base}.{w}.trellis"), "trellis", tp_rank, tp_size))
            layer.w13_suh.data[e, idx].copy_(shard_exl3_col(get(f"{base}.{w}.suh"), "suh", tp_rank, tp_size))
            layer.w13_svh.data[e, idx].copy_(shard_exl3_col(get(f"{base}.{w}.svh"), "svh", tp_rank, tp_size))
        w2 = names[2]
        h2.host[i].copy_(shard_exl3_row(get(f"{base}.{w2}.trellis"), "trellis", tp_rank, tp_size))
        layer.w2_suh.data[e].copy_(shard_exl3_row(get(f"{base}.{w2}.suh"), "suh", tp_rank, tp_size))
        layer.w2_svh.data[e].copy_(shard_exl3_row(get(f"{base}.{w2}.svh"), "svh", tp_rank, tp_size))
    logger.info("EXL3 host experts: %s cold experts loaded at %d-bit from %s", getattr(layer, "layer_name", "?"),
                getattr(layer, "_exl3_cold_k", -1), _EXL3_HOST_COLD_PACK)


class _CudaAlias:
    """__cuda_array_interface__ over a device-accessible pointer (pinned host memory under UVA)."""

    def __init__(self, ptr: int, shape, typestr: str):
        self.__cuda_array_interface__ = {"shape": tuple(shape), "typestr": typestr, "data": (int(ptr), False),
                                         "version": 3, "strides": None}


def _uva_alias(host: torch.Tensor) -> torch.Tensor:
    assert host.is_pinned(), "host expert storage must be pinned"
    typestr = {torch.int16: "<i2", torch.float16: "<f2", torch.int32: "<i4"}[host.dtype]
    return torch.as_tensor(_CudaAlias(host.data_ptr(), host.shape, typestr), device="cuda")


_EXL3_HOST_THP = os.environ.get("EXL3_HOST_THP", "0") == "1"
_THP_STATS = [0, 0]   # bytes advised, calls


def _madvise_hugepage(t: torch.Tensor) -> None:
    """integrate2: MADV_HUGEPAGE on the 2 MB-aligned interior of a fresh (untouched) CPU tensor. The CPU expert kernel walks
    768-byte chunks 6.9-30 KB apart (native trellis layout): with 4 KB pages that is one TLB miss / page walk per chunk and no
    hardware prefetch across chunks; the GPU's PCIe reads go through the IOMMU (DMA-FQ domains) with the same page size. THP is
    'madvise' on the tested host, so only advised ranges get huge pages; a failed allocation silently falls back to 4 KB pages."""
    import ctypes
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        addr, n = int(t.data_ptr()), int(t.numel() * t.element_size())
        a0 = (addr + (2 << 20) - 1) & ~((2 << 20) - 1)
        a1 = (addr + n) & ~((2 << 20) - 1)
        if a1 > a0:
            rc = libc.madvise(ctypes.c_void_p(a0), ctypes.c_size_t(a1 - a0), 14)   # MADV_HUGEPAGE
            if rc == 0:
                _THP_STATS[0] += a1 - a0
                _THP_STATS[1] += 1
                if _THP_STATS[1] == 1:
                    logger.info("EXL3 host rows: MADV_HUGEPAGE (EXL3_HOST_THP=1)")
            else:
                getattr(logger, "warning_once", logger.warning)("EXL3 host rows: madvise(MADV_HUGEPAGE) failed, errno %d", ctypes.get_errno())
    except Exception as exc:
        getattr(logger, "warning_once", logger.warning)("EXL3 host rows: MADV_HUGEPAGE skipped: %r", exc)


class _HostExpertTrellis:
    """Storage for one stacked trellis param split into hot (GPU) and cold (pinned host) rows."""

    def __init__(self, n_exp: int, cold_ids, row_shape, device, host_row_shape=None):
        self.n_exp = n_exp
        self.cold = sorted(cold_ids)
        cold_set = set(self.cold)
        self.hot = [e for e in range(n_exp) if e not in cold_set]
        self.slot = {}
        for i, e in enumerate(self.hot):
            self.slot[e] = ("gpu", i)
        for i, e in enumerate(self.cold):
            self.slot[e] = ("host", i)
        self.gpu = torch.empty((len(self.hot),) + tuple(row_shape), dtype=torch.int16, device=device)
        if _EXL3_COLD_ON_GPU:
            # Beam (2026-10-17): VRAM cold tier -- the "cold" experts stay on the GPU, at the cold pack's lower K
            # (EXL3_HOST_COLD_PACK). Same split launch (hot K / cold K), no PCIe.
            self.host = torch.empty((len(self.cold),) + tuple(host_row_shape or row_shape), dtype=torch.int16, device=device)
            self.host_alias = self.host
            return
        # explicit device: vLLM builds models under a CUDA default device. Exact-size pageable buffer + cudaHostRegister
        # instead of .pin_memory(): torch's caching host allocator rounds to powers of two (~2x host RAM here -> OOM).
        self.host = torch.empty((len(self.cold),) + tuple(host_row_shape or row_shape), dtype=torch.int16, device="cpu")
        if self.host.numel() and _EXL3_HOST_THP:
            _madvise_hugepage(self.host)   # before the pages are touched: cudaHostRegister faults them in as 2 MB pages
        if self.host.numel():
            err = torch.cuda.cudart().cudaHostRegister(self.host.data_ptr(), self.host.numel() * 2, 3)  # Portable|Mapped
            if "success" not in str(err).lower() and str(err) != "0":
                raise RuntimeError(f"cudaHostRegister failed: {err}")
        self.host_alias = _uva_alias(self.host) if len(self.cold) else None

    def row(self, e: int) -> torch.Tensor:
        where, i = self.slot[e]
        return self.gpu[i] if where == "gpu" else self.host[i]

    def cuda_row(self, e: int) -> torch.Tensor:
        where, i = self.slot[e]
        return self.gpu[i] if where == "gpu" else self.host_alias[i]


class Exl3MoEMethod(FusedMoEMethodBase):
    """Packed MCG trellis experts: create/load packed tensors, LinearEXL3 apply."""

    def __init__(
        self, moe, quant_config: Exl3Config, bits: int | None = None
    ) -> None:
        super().__init__(moe)
        self.quant_config = quant_config
        # One method instance per RoutedExperts layer, so this is per-layer K.
        self.bits = int(bits) if bits is not None else quant_config.bits
        self._logged = False

    def get_fused_moe_quant_config(self, layer: "RoutedExperts") -> FusedMoEQuantConfig | None:
        return None

    def create_weights(
        self,
        layer: "RoutedExperts",
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del params_dtype
        if hidden_size % 16 or intermediate_size_per_partition % 16:
            raise ValueError(
                "EXL3 trellis tiles are 16-wide; "
                f"hidden={hidden_size} intermediate_local={intermediate_size_per_partition}"
            )
        k_words = self.bits * 16
        in_tiles = hidden_size // 16
        out_tiles = intermediate_size_per_partition // 16

        extra = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader"}

        # w13_* : stacked [expert, {gate=0, up=1}, ...] so the stock
        # expert_params_mapping (experts.w13_ + suffix) hits these names.
        _cold = _host_plan_for(str(getattr(layer, "layer_name", "")))
        if _cold:
            _dev = torch.device("cuda", torch.cuda.current_device())
            _ckw = _cold_pack_bits() * 16 if _EXL3_HOST_COLD_PACK else k_words
            layer._exl3_cold_k = _ckw // 16
            layer._exl3_host13 = _HostExpertTrellis(num_experts, _cold, (2, in_tiles, out_tiles, k_words), _dev, host_row_shape=(2, in_tiles, out_tiles, _ckw))
            layer._exl3_host2 = _HostExpertTrellis(num_experts, _cold, (out_tiles, in_tiles, k_words), _dev, host_row_shape=(out_tiles, in_tiles, _ckw))
            layer._exl3_num_experts = num_experts
            # placeholder with the right leading dim (n_exp) but no trellis payload; loads are redirected
            w13_trellis = Parameter(torch.empty(num_experts, 1, dtype=torch.int16, device=_dev), requires_grad=False)
            logger.info("EXL3 host experts: %s keeps %d/%d experts in %s",
                        getattr(layer, "layer_name", "?"), len(_cold), num_experts,
                        "the VRAM cold tier" if _EXL3_COLD_ON_GPU else "pinned host RAM")
        else:
            w13_trellis = Parameter(
                torch.empty(
                    num_experts, 2, in_tiles, out_tiles, k_words, dtype=torch.int16
                ),
                requires_grad=False,
            )
        w13_suh = Parameter(
            torch.empty(num_experts, 2, hidden_size, dtype=torch.float16),
            requires_grad=False,
        )
        w13_svh = Parameter(
            torch.empty(
                num_experts, 2, intermediate_size_per_partition, dtype=torch.float16
            ),
            requires_grad=False,
        )
        w13_mcg = Parameter(
            torch.zeros(num_experts, 2, 1, dtype=torch.int32),
            requires_grad=False,
        )
        w13_mul1 = Parameter(
            torch.zeros(num_experts, 2, 1, dtype=torch.int32),
            requires_grad=False,
        )
        if _cold:
            w2_trellis = Parameter(torch.empty(num_experts, 1, dtype=torch.int16, device=_dev), requires_grad=False)
        else:
            w2_trellis = Parameter(
                torch.empty(
                    num_experts, out_tiles, in_tiles, k_words, dtype=torch.int16
                ),
                requires_grad=False,
            )
        w2_suh = Parameter(
            torch.empty(
                num_experts, intermediate_size_per_partition, dtype=torch.float16
            ),
            requires_grad=False,
        )
        w2_svh = Parameter(
            torch.empty(num_experts, hidden_size, dtype=torch.float16),
            requires_grad=False,
        )
        w2_mcg = Parameter(
            torch.zeros(num_experts, 1, dtype=torch.int32),
            requires_grad=False,
        )
        w2_mul1 = Parameter(
            torch.zeros(num_experts, 1, dtype=torch.int32),
            requires_grad=False,
        )

        packed = {
            "w13_trellis": w13_trellis,
            "w13_suh": w13_suh,
            "w13_svh": w13_svh,
            "w13_mcg": w13_mcg,
            "w13_mul1": w13_mul1,
            "w2_trellis": w2_trellis,
            "w2_suh": w2_suh,
            "w2_svh": w2_svh,
            "w2_mcg": w2_mcg,
            "w2_mul1": w2_mul1,
        }
        for name, param in packed.items():
            layer.register_parameter(name, param)
            set_weight_attrs(param, extra)
            param.weight_loader = self._load_exl3
            param._exl3_owner = layer
        if hasattr(layer, "w13_weight") or hasattr(layer, "w2_weight"):
            raise RuntimeError("EXL3 create_weights must not allocate dense expert weights")

        layer._exl3_hidden_size = hidden_size
        layer._exl3_intermediate_local = intermediate_size_per_partition
        layer._exl3_k_words = k_words
        layer._exl3_bits = self.bits
        # vLLM's generic RoutedExperts.load_weights treats any 3-D checkpoint
        # tensor as fused stacked experts and unbinds it per expert; an EXL3
        # per-expert trellis is 3-D by construction. Route this layer's tensors
        # through a per-expert loader instead (instance attribute shadows the
        # class method for AutoWeightsLoader; direct-calling models are unaffected).
        layer.load_weights = _exl3_routed_experts_loader(layer)

    def _load_exl3(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str = "w1",
        expert_id: int = 0,
        return_success: bool = False,
    ) -> bool | None:
        layer = param
        # param is the Parameter; expert_id is already physical. Map to local
        # via the owning module if present on the weight_loader closure... we
        # look up from param's __dict__ after register. RoutedExperts.weight_loader
        # maps global→local; glm5next calls *our* loader, so map here.
        owner = getattr(param, "_exl3_owner", None)
        if owner is not None:
            local_id = owner._map_global_expert_id_to_local_expert_id(expert_id)
            if local_id == -1:
                return False if return_success else None
            expert_id = local_id

        tp_rank, tp_size = _resolve_tp_geometry(owner, layer)
        suffix = _suffix_from_mapped_name(weight_name)
        loaded = loaded_weight.detach().contiguous()
        if suffix in ("mcg", "mul1"):
            # Codebook markers are scalars ([] or [1]); keep the value per expert
            # tensor so process_weights_after_loading can pick the codebook.
            if shard_id in ("w1", "w3"):
                dest = param.data[expert_id, 0 if shard_id == "w1" else 1]
            elif shard_id == "w2":
                dest = param.data[expert_id]
            else:
                raise ValueError(f"unknown EXL3 shard_id={shard_id}")
            dest.fill_(int(loaded.reshape(-1)[0].item()) if loaded.numel() else 0)
            return True if return_success else None
        _h13 = getattr(owner, "_exl3_host13", None) if owner is not None else None
        if (_h13 is not None and _EXL3_HOST_COLD_PACK and suffix == "trellis"
                and _h13.slot.get(expert_id, ("gpu", 0))[0] == "host"):
            return True if return_success else None   # filled from the cold pack in process_weights_after_loading
        if shard_id in ("w1", "w3"):
            shard_idx = 0 if shard_id == "w1" else 1
            sharded = shard_exl3_col(loaded, suffix, tp_rank, tp_size)
            if _h13 is not None and suffix == "trellis":
                dest = _h13.row(expert_id)[shard_idx]
            else:
                dest = param.data[expert_id, shard_idx]
        elif shard_id == "w2":
            sharded = shard_exl3_row(loaded, suffix, tp_rank, tp_size)
            if _h13 is not None and suffix == "trellis":
                dest = owner._exl3_host2.row(expert_id)
            else:
                dest = param.data[expert_id]
        else:
            raise ValueError(f"unknown EXL3 shard_id={shard_id}")

        if tuple(dest.shape) != tuple(sharded.shape):
            raise RuntimeError(
                f"EXL3 load shape mismatch {weight_name} shard={shard_id} "
                f"expert={expert_id}: dest {tuple(dest.shape)} != "
                f"loaded {tuple(sharded.shape)}"
            )
        dest.copy_(sharded)
        return True if return_success else None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not hasattr(layer, "w13_trellis"):
            return
        # Bind owner for any late loads; stitch LinearEXL3 handles.
        for name in (
            "w13_trellis",
            "w13_suh",
            "w13_svh",
            "w13_mcg",
            "w13_mul1",
            "w2_trellis",
            "w2_suh",
            "w2_svh",
            "w2_mcg",
            "w2_mul1",
        ):
            getattr(layer, name)._exl3_owner = layer
        _check_moe_codebook_markers(layer.w13_mcg, layer.w13_mul1, "w13")
        _check_moe_codebook_markers(layer.w2_mcg, layer.w2_mul1, "w2")

        n_exp = int(layer.w13_trellis.shape[0])
        inners: list[dict[str, Any]] = []
        _h13 = getattr(layer, "_exl3_host13", None)
        _h2 = getattr(layer, "_exl3_host2", None)
        if _h13 is not None and _EXL3_HOST_COLD_PACK:
            _fill_cold_from_pack(layer, _h13, _h2)
        if _h13 is not None:
            # split launch: [n_exp + 1] bool, True for host-resident experts (+ the invalid-route sentinel slot)
            _cm = torch.zeros(n_exp + 1, dtype=torch.bool, device=torch.device("cuda", torch.cuda.current_device()))
            _cm[torch.tensor(_h13.cold, dtype=torch.long)] = True
            _cm[n_exp] = True
            layer._exl3_cold_mask = _cm
            if _EXL3_HOST_DMA and _h2 is not None and len(_h13.cold):
                _dma_register(layer, _h13, _h2, _cm.device)
        _t13 = (lambda e, i: _h13.cuda_row(e)[i]) if _h13 is not None else (lambda e, i: layer.w13_trellis[e, i])
        _t2 = (lambda e: _h2.cuda_row(e)) if _h2 is not None else (lambda e: layer.w2_trellis[e])
        for e in range(n_exp):
            gate = make_linear_exl3(
                _t13(e, 0),
                layer.w13_suh[e, 0],
                layer.w13_svh[e, 0],
                _moe_marker_or_none(layer.w13_mcg[e, 0]),
                _moe_marker_or_none(layer.w13_mul1[e, 0]),
            )
            up = make_linear_exl3(
                _t13(e, 1),
                layer.w13_suh[e, 1],
                layer.w13_svh[e, 1],
                _moe_marker_or_none(layer.w13_mcg[e, 1]),
                _moe_marker_or_none(layer.w13_mul1[e, 1]),
            )
            down = make_linear_exl3(
                _t2(e),
                layer.w2_suh[e],
                layer.w2_svh[e],
                _moe_marker_or_none(layer.w2_mcg[e]),
                _moe_marker_or_none(layer.w2_mul1[e]),
            )
            inners.append({"gate": gate, "up": up, "down": down})
        layer._exl3_inners = inners
        # Codebook flags (mcg, mul1) per projection for the fused kernel launch;
        # every expert in a layer must agree.
        if inners:
            flags = tuple(
                bool(getattr(inners[0][w], a, d))
                for w in ("gate", "up", "down")
                for a, d in (("mcg", True), ("mul1", False))
            )
            for e, inner in enumerate(inners):
                f_e = tuple(
                    bool(getattr(inner[w], a, d))
                    for w in ("gate", "up", "down")
                    for a, d in (("mcg", True), ("mul1", False))
                )
                if f_e != flags:
                    raise RuntimeError(
                        f"EXL3 experts disagree on codebook: expert {e} {f_e} vs expert 0 {flags}"
                    )
            layer._exl3_codebook_flags = flags
        fused_ok = False
        fused_err = None
        # Native dispatch has its own environment control and must still build
        # pointer tables when the legacy EXL3_FUSED_MOE switch is disabled.
        backend = get_moe_kernel_backend()
        if fused_moe_enabled() or backend == "native":
            try:
                has_native = backend == "native" and native_moe_kernel_available()
                has_exllamav3 = _exllamav3_moe_available()
                if has_native or has_exllamav3:
                    build_exl3_fused_state(layer, inners)
                    fused_ok = True
                else:
                    fused_err = "no native or exllamav3 MoE kernel available"
            except Exception as exc:
                fused_err = repr(exc)
                layer._exl3_ptrs = None
        if _HC_SLOTS and fused_ok and _h13 is not None and _h2 is not None and len(_h13.cold):
            _hc_register(layer, _h13, _h2, inners)
        if _CPU_EXPERTS and fused_ok and _h13 is not None and _h2 is not None and len(_h13.cold):
            _cpu_register(layer, _h13, _h2)
        if not self._logged and self.bits != self.quant_config.bits:
            logger.info(
                "EXL3 per-layer K override: layer prefix %s uses bits=%d (base %d)",
                getattr(layer, "layer_name", None) or getattr(layer, "prefix", "?"),
                self.bits,
                self.quant_config.bits,
            )
        if not self._logged:
            if fused_ok:
                logger.info(
                    "EXL3 MCG trellis engaged for routed experts: bits=%s "
                    "experts_local=%s hidden=%s intermediate_local=%s "
                    "fused_moe=exl3_moe concurrency=%s "
                    "(no BF16 expert reconstruct at load)",
                    self.bits,
                    n_exp,
                    layer._exl3_hidden_size,
                    layer._exl3_intermediate_local,
                    getattr(layer, "_exl3_fused_concurrency", "?"),
                )
            else:
                logger.info(
                    "EXL3 MCG trellis engaged for routed experts: bits=%s "
                    "experts_local=%s hidden=%s intermediate_local=%s "
                    "fused_moe=python_loop (%s) "
                    "(no BF16 expert reconstruct at load)",
                    self.bits,
                    n_exp,
                    layer._exl3_hidden_size,
                    layer._exl3_intermediate_local,
                    fused_err or "EXL3_FUSED_MOE=0",
                )
            self._logged = True

    def apply(
        self,
        layer: "RoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: "SharedExperts | None",
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input
        raw_limit = getattr(self.moe, "swiglu_limit", None)
        try:
            parsed_limit = float(raw_limit)
        except (TypeError, ValueError, OverflowError):
            parsed_limit = None
        limit = (
            parsed_limit
            if parsed_limit is not None
            and math.isfinite(parsed_limit)
            and parsed_limit > 0
            else None
        )
        return apply_exl3_experts(
            x, topk_ids, topk_weights, layer, limit=limit
        )


# ---------------------------------------------------------------------------
# Row-wise EXL3 embedding tables (exllamav3 n-gram format)
# ---------------------------------------------------------------------------

NGRAM_ROW_DIM = 160
NGRAM_MUL1 = 0x83DCD12D


def ngram_words_per_row(bits: int) -> int:
    """Packed int16 words per row: one fp16 scale word plus the K-bit ring bitstream."""
    return 1 + NGRAM_ROW_DIM * int(bits) // 16


def _fp16_from_bits(bits16: int, device) -> torch.Tensor:
    signed = bits16 - 0x10000 if bits16 >= 0x8000 else bits16
    return torch.tensor([signed], dtype=torch.int16, device=device).view(torch.float16)


# Reimplements the mul1 codebook arithmetic of ExLlamaV3's ngram_codec
# (Copyright (c) 2025 Turboderp, MIT); see THIRD_PARTY_NOTICES.md.
def ngram_mul1_codebook(device) -> torch.Tensor:
    """The 65536-entry mul1 codebook as fp16, as exllamav3's cached table."""
    state = torch.arange(65536, device=device, dtype=torch.int64)
    prod = (state * NGRAM_MUL1) & 0xFFFFFFFF
    h = 1024.0 + (
        (prod & 0xFF) + ((prod >> 8) & 0xFF) + ((prod >> 16) & 0xFF) + ((prod >> 24) & 0xFF)
    ).to(torch.float32)
    k_inv = _fp16_from_bits(0x1EEE, device).to(torch.float32)
    k_bias = _fp16_from_bits(0xC931, device).to(torch.float32)
    return (h * k_inv + k_bias).to(torch.float16)


def _ngram_bit_tables(bits: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """(word index, bit index) of stream bit m of element i.

    Bit m of element i lives at ring position ((i - m // K) mod ROW_DIM) * K + m % K,
    offset by one for the scale word.
    """
    i = torch.arange(NGRAM_ROW_DIM, device=device, dtype=torch.int64).unsqueeze(1)
    m = torch.arange(16, device=device, dtype=torch.int64).unsqueeze(0)
    pos = (i - m // bits) % NGRAM_ROW_DIM
    sb = pos * bits + m % bits
    return 1 + (sb >> 4), sb & 15


# Reimplements the row layout of ExLlamaV3's ngram_codec / ngram_dequant
# kernel (Copyright (c) 2025 Turboderp, MIT); see THIRD_PARTY_NOTICES.md.
def ngram_dequant_rows_torch(
    packed: torch.Tensor,
    bits: int,
    heads: torch.Tensor,
    head_bias: torch.Tensor,
    chunk: int = 8192,
) -> torch.Tensor:
    """Pure-torch twin of ``exllamav3_ext.ngram_dequant`` (fallback and test oracle).

    packed: (N, words) int16; heads: (N,) int; head_bias: (num_heads, ROW_DIM) fp16.
    Returns (N, ROW_DIM) fp16: codebook[state] * scale + head_bias[head].
    """
    device = packed.device
    widx, bidx = _ngram_bit_tables(bits, device)
    codebook = ngram_mul1_codebook(device)
    shifts = torch.arange(16, device=device, dtype=torch.int64)
    out = torch.empty(packed.shape[0], NGRAM_ROW_DIM, dtype=torch.float16, device=device)
    for s in range(0, packed.shape[0], chunk):
        p = packed[s : s + chunk]
        scale = p[:, 0].contiguous().view(torch.float16).to(torch.float32)
        words = (p.to(torch.int64) & 0xFFFF)[:, widx]
        state = (((words >> bidx) & 1) << shifts).sum(-1)
        vals = codebook[state].to(torch.float32)
        bias = head_bias[heads[s : s + chunk].to(torch.int64)].to(torch.float32)
        out[s : s + chunk] = (vals * scale.unsqueeze(1) + bias).to(torch.float16)
    return out


class Exl3EmbeddingMethod(QuantizeMethodBase):
    """Row-wise EXL3 embedding table in exllamav3's n-gram format.

    Each row is stored packed: word 0 holds the row's fp16 scale, the remaining
    ROW_DIM * K / 16 int16 words hold a tail-biting ring bitstream of 160 K-bit
    trellis states. A lookup gathers packed rows and decodes them on the fly
    (mul1 codebook * scale + per-head bias) into fp16, so the table stays at K
    bits per weight in device memory (32.6 GB for the Qwen3.8-Flash-Next table
    instead of 102 GB as bf16). Checkpoint layout under the table prefix:
    ``shard_<i>.trellis`` int16 [rows_per_shard, words], ``head_bias`` fp16
    [heads, 160], ``head_offsets`` / ``head_vocab_sizes`` int64 [heads],
    ``layer_multipliers`` int64 [n]. Shard parameters are registered as child
    modules so vLLM's AutoWeightsLoader lands them by name; they alias one
    contiguous table used for the gather.
    """

    def __init__(self, quant_config: Exl3Config, spec: dict[str, Any]) -> None:
        self.quant_config = quant_config
        self.bits = int(spec["bits"])
        self.num_shards = int(spec["num_shards"])
        self.rows_per_shard = int(spec["rows_per_shard"])
        self.num_heads = int(spec["num_heads"])
        self.words = ngram_words_per_row(self.bits)
        kernel = os.environ.get("VLLM_EXL3_NGRAM_KERNEL", "ext").strip().lower()
        if kernel not in ("ext", "torch"):
            raise ValueError(
                f"VLLM_EXL3_NGRAM_KERNEL must be 'ext' or 'torch', got {kernel!r}"
            )
        self.kernel = kernel
        self._ext = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, extra_weight_attrs
        if int(input_size_per_partition) != NGRAM_ROW_DIM:
            raise ValueError(
                f"EXL3 n-gram rows are {NGRAM_ROW_DIM} wide; layer asks for "
                f"{int(input_size_per_partition)}"
            )
        total_rows = self.num_shards * self.rows_per_shard
        parts = [int(s) for s in output_partition_sizes]
        if int(output_size) != total_rows or parts != [total_rows]:
            raise ValueError(
                "EXL3 n-gram table geometry mismatch: vLLM built "
                f"{int(output_size)} rows (partitions {parts}) but the checkpoint "
                f"holds {self.num_shards} shards x {self.rows_per_shard} rows = {total_rows}"
            )
        _, tp_size = _resolve_tp_geometry(layer)
        if int(tp_size) != 1:
            raise RuntimeError("EXL3 n-gram embedding supports tensor parallel size 1 only")

        table = torch.empty(
            self.num_shards, self.rows_per_shard, self.words, dtype=torch.int16
        )
        loaded: set[int] = set()
        for i in range(self.num_shards):
            shard = torch.nn.Module()
            p = Parameter(table[i], requires_grad=False)
            p.weight_loader = self._make_shard_loader(i, loaded)
            shard.register_parameter("trellis", p)
            layer.add_module(f"shard_{i}", shard)
        aux = {
            "head_bias": Parameter(
                torch.zeros(self.num_heads, NGRAM_ROW_DIM, dtype=torch.float16),
                requires_grad=False,
            ),
            "head_offsets": Parameter(
                torch.full((self.num_heads,), -1, dtype=torch.int64), requires_grad=False
            ),
            "head_vocab_sizes": Parameter(
                torch.zeros(self.num_heads, dtype=torch.int64), requires_grad=False
            ),
            "layer_multipliers": Parameter(
                torch.zeros(0, dtype=torch.int64), requires_grad=False
            ),
        }
        aux_loaded: set[str] = set()
        for name, p in aux.items():
            p.weight_loader = self._make_aux_loader(name, aux_loaded)
            layer.register_parameter(name, p)
        layer._exl3_ngram_table = table
        layer._exl3_ngram_loaded = loaded
        layer._exl3_ngram_aux_loaded = aux_loaded
        layer._exl3_ngram_dtype = params_dtype

    def _make_shard_loader(self, index: int, loaded: set[int]):
        rows, words, bits = self.rows_per_shard, self.words, self.bits

        def weight_loader(param: Parameter, loaded_weight: torch.Tensor, loaded_shard_id=None):
            del loaded_shard_id
            if loaded_weight.dtype != torch.int16 or tuple(loaded_weight.shape) != (rows, words):
                raise ValueError(
                    f"EXL3 n-gram shard {index}: expected int16 ({rows}, {words}) for "
                    f"K={bits}, got {loaded_weight.dtype} {tuple(loaded_weight.shape)}"
                )
            param.data.copy_(loaded_weight)
            loaded.add(index)

        return weight_loader

    def _make_aux_loader(self, name: str, aux_loaded: set[str]):
        def weight_loader(param: Parameter, loaded_weight: torch.Tensor, loaded_shard_id=None):
            del loaded_shard_id
            if name == "layer_multipliers":
                param.data = loaded_weight.to(device=param.device, dtype=param.dtype).clone()
            else:
                if tuple(loaded_weight.shape) != tuple(param.shape):
                    raise ValueError(
                        f"EXL3 n-gram {name}: expected shape {tuple(param.shape)}, "
                        f"got {tuple(loaded_weight.shape)}"
                    )
                param.data.copy_(loaded_weight.to(dtype=param.dtype))
            aux_loaded.add(name)

        return weight_loader

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        table = getattr(layer, "_exl3_ngram_table", None)
        if table is None:
            return
        loaded = layer._exl3_ngram_loaded
        missing = [i for i in range(self.num_shards) if i not in loaded]
        if missing:
            raise RuntimeError(
                f"EXL3 n-gram table: {len(missing)} of {self.num_shards} shards never "
                f"loaded (first missing: {missing[:8]})"
            )
        aux_missing = [
            n for n in ("head_bias", "head_offsets", "head_vocab_sizes")
            if n not in layer._exl3_ngram_aux_loaded
        ]
        if aux_missing:
            raise RuntimeError(f"EXL3 n-gram table: aux tensors never loaded: {aux_missing}")
        if layer.shard_0.trellis.data_ptr() != table.data_ptr():
            raise RuntimeError(
                "EXL3 n-gram shard parameters no longer alias the packed table; refusing to serve"
            )
        offs = layer.head_offsets.detach().cpu().tolist()
        sizes = layer.head_vocab_sizes.detach().cpu().tolist()
        total_rows = self.num_shards * self.rows_per_shard
        consistent = (
            offs[0] == 0
            and all(offs[i + 1] == offs[i] + sizes[i] for i in range(len(offs) - 1))
            and offs[-1] + sizes[-1] <= total_rows
        )
        if not consistent:
            raise RuntimeError(
                f"EXL3 n-gram head layout inconsistent with the table: offsets={offs} "
                f"sizes={sizes} rows={total_rows}"
            )
        layer._exl3_ngram_rows = table.view(-1, self.words)
        layer._exl3_ngram_head_offsets = layer.head_offsets.data.contiguous()
        layer._exl3_ngram_head_bias = layer.head_bias.data.contiguous()
        layer._exl3_opaque_name = _exl3_register_opaque_layer(layer, "ngram")
        if self.kernel == "ext":
            ext = load_exllamav3_ext()
            if hasattr(ext, "ngram_dequant"):
                self._ext = ext
            else:
                logger.warning(
                    "exllamav3_ext has no ngram_dequant; the EXL3 n-gram table falls back "
                    "to the torch decoder"
                )
                self.kernel = "torch"
        logger.info(
            "EXL3 n-gram embedding ready: %d shards x %d rows, K=%d, %d heads, "
            "%.2f GiB packed, kernel=%s",
            self.num_shards, self.rows_per_shard, self.bits, self.num_heads,
            table.numel() * 2 / 2**30, self.kernel,
        )

    def _lookup_packed(self, layer: torch.nn.Module, ids_flat: torch.Tensor) -> torch.Tensor:
        return layer._exl3_ngram_rows.index_select(0, ids_flat)

    def _heads_for(self, layer: torch.nn.Module, ids_flat: torch.Tensor) -> torch.Tensor:
        found = torch.searchsorted(layer._exl3_ngram_head_offsets, ids_flat, right=True) - 1
        return found.clamp_(0, self.num_heads - 1).to(torch.int32)

    def _decode(self, layer: torch.nn.Module, packed: torch.Tensor, heads: torch.Tensor) -> torch.Tensor:
        bias = layer._exl3_ngram_head_bias
        if self.kernel == "ext" and self._ext is not None:
            out = torch.empty(
                packed.shape[0], NGRAM_ROW_DIM, dtype=torch.float16, device=packed.device
            )
            self._ext.ngram_dequant(packed, self.bits, heads, bias, out)
            return out
        return ngram_dequant_rows_torch(packed, self.bits, heads, bias)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        name = getattr(layer, "_exl3_opaque_name", None)
        if name is not None and _EXL3_OPS_READY:
            return torch.ops.vllm.exl3_ngram_lookup(input_, name)
        return self._embedding_impl(layer, input_)

    def _embedding_impl(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        if getattr(layer, "_exl3_ngram_rows", None) is None:
            raise RuntimeError("EXL3 n-gram table was not finalized after weight load")
        ids = input_.reshape(-1).to(torch.int64)
        packed = self._lookup_packed(layer, ids)
        heads = self._heads_for(layer, ids)
        out = self._decode(layer, packed, heads)
        return out.to(layer._exl3_ngram_dtype).view(*input_.shape, NGRAM_ROW_DIM)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None):
        raise NotImplementedError("EXL3 n-gram tables only support embedding lookup")


# ---------------------------------------------------------------------------
# torch.compile opacity: vLLM traces the model forward with fullgraph dynamo, which
# cannot step into exllamav3's pybind kernels. The dense linear forward and the
# n-gram lookup run behind vLLM custom ops, looked up by a stable layer name.
# ---------------------------------------------------------------------------

_EXL3_OPAQUE_LAYERS: dict[str, Any] = {}
_EXL3_OPS_READY = False


def _exl3_register_opaque_layer(layer: torch.nn.Module, kind: str) -> str:
    stable = (
        getattr(layer, "_exl3_prefix", None)
        or getattr(layer, "prefix", None)
        or getattr(layer, "layer_name", None)
        or f"id{id(layer)}"
    )
    name = f"exl3_{kind}:{stable}"
    _EXL3_OPAQUE_LAYERS[name] = layer
    return name


def _exl3_linear_forward_op(x: torch.Tensor, layer_name: str) -> torch.Tensor:
    layer = _EXL3_OPAQUE_LAYERS[layer_name]
    return layer.quant_method._apply_impl(layer, x)


def _exl3_linear_forward_fake(x: torch.Tensor, layer_name: str) -> torch.Tensor:
    layer = _EXL3_OPAQUE_LAYERS[layer_name]
    out = int(
        sum(
            getattr(
                layer, "_exl3_linear_true_out", layer._exl3_linear_output_partition_sizes
            )
        )
    )
    return x.new_empty(*x.shape[:-1], out)


def _exl3_ngram_lookup_op(ids: torch.Tensor, layer_name: str) -> torch.Tensor:
    layer = _EXL3_OPAQUE_LAYERS[layer_name]
    return layer.quant_method._embedding_impl(layer, ids)


def _exl3_ngram_lookup_fake(ids: torch.Tensor, layer_name: str) -> torch.Tensor:
    layer = _EXL3_OPAQUE_LAYERS[layer_name]
    return ids.new_empty(*ids.shape, NGRAM_ROW_DIM, dtype=layer._exl3_ngram_dtype)


def _exl3_register_custom_ops() -> bool:
    global _EXL3_OPS_READY
    if _EXL3_OPS_READY:
        return True
    try:
        try:
            from vllm.utils.torch_utils import direct_register_custom_op
        except ImportError:
            from vllm.utils import direct_register_custom_op
    except ImportError:
        return False
    try:
        if not hasattr(torch.ops.vllm, "exl3_linear_forward"):
            direct_register_custom_op(
                op_name="exl3_linear_forward",
                op_func=_exl3_linear_forward_op,
                mutates_args=[],
                fake_impl=_exl3_linear_forward_fake,
            )
        if not hasattr(torch.ops.vllm, "exl3_ngram_lookup"):
            direct_register_custom_op(
                op_name="exl3_ngram_lookup",
                op_func=_exl3_ngram_lookup_op,
                mutates_args=[],
                fake_impl=_exl3_ngram_lookup_fake,
            )
    except Exception as exc:  # pragma: no cover - registration is best effort
        logger.warning("EXL3 custom op registration failed; eager fallback: %r", exc)
        return False
    _EXL3_OPS_READY = True
    return True


if _VLLM_AVAILABLE and _TORCH_AVAILABLE:
    _exl3_register_custom_ops()



def _env_prefill_sync_rows() -> int:
    raw = os.environ.get("VLLM_EXL3_PREFILL_SYNC", "").strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 256


_EXL3_PREFILL_SYNC = _env_prefill_sync_rows()


def _prefill_sync(rows: int) -> None:
    """Workaround for the nightly V2 runner wedge on 33..144-row prefills: serialize the
    CPU against the device before each EXL3 kernel call of a prefill step. Off unless
    VLLM_EXL3_PREFILL_SYNC=<max_rows> is set; never inside CUDA graph capture; never for
    single-row (decode) calls, so decode speed is unchanged."""
    if 1 < rows <= _EXL3_PREFILL_SYNC and not torch.cuda.is_current_stream_capturing():
        torch.cuda.synchronize()


_EXL3_GEMV_MAX_ROWS = 2
_EXL3_RECONSTRUCT_THRESHOLD = 144


def _env_int(name: str, default: int) -> int:
    """Return an int from the environment with a fallback."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw, 10)
    except (ValueError, TypeError):
        return default


_EXL3_RECON_MIN_ROWS = _env_int("VLLM_EXL3_RECONSTRUCT_MIN_ROWS", 17)
_EXL3_COOP_GEMM = os.environ.get("VLLM_EXL3_COOP_GEMM", "").strip() in ("1", "true", "yes")


# Beam speed round 2 (2026-10-17): fused dense projections. A fused vLLM linear (QKV(+gate) / gate_up) is several EXL3
# shards sharing one input; the stock path runs one exllamav3 GEMM per shard into fp32, then torch.cat + casts (~5 launches
# per attention block at decode). EXL3_FUSED_DENSE_ROWS=<rows> (0 = off, 32 = exllamav3's own limit) runs all shards of a
# call with at most that many rows as ONE sliced exl3_mgemm (exllamav3 SlicedMultiLinear scheme: equal-width column slices,
# a multiple of 128 and >= 256; each slice writes straight into its columns of the concatenated fp16 output, row stride =
# total width). Pointer tables are built at load (graph capture forbids host->device copies); the per-call output pointers
# are a device add on a fixed offset table, so the call is graph-capturable.
_EXL3_FUSED_DENSE_ROWS = int(os.environ.get("EXL3_FUSED_DENSE_ROWS", "0") or 0)


# Beam speed round 3 (2026-10-17): fused decode routing prep. At decode the MoE call's argument prep (map_topk_to_local,
# counts via scatter_add, argsort, token/weight gathers, masked fills, hot/cold signed counts, casts) is ~25 tiny kernels per
# layer (~35 us). EXL3_FUSED_PREP=1 does it in ONE Triton program for calls with tokens * topk <= 512 and no expert_map:
# stable sort of key = expert * 512 + pair index (expert-sorted pairs, original order within an expert), histogram counts,
# fp16 weights, and the split launch's cold/hot counts. Graph-capturable; any other call keeps the original prep.
_EXL3_FUSED_PREP = os.environ.get("EXL3_FUSED_PREP", "0") == "1"
_DS41_PREP_KERNEL = None


def _ds41_prep_kernel():
    global _DS41_PREP_KERNEL
    if _DS41_PREP_KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _prep(ids_ptr, w_ptr, cold_ptr, cnt_ptr, tok_ptr, ws_ptr, hot_ptr, cc_ptr, N, n_exp,
                  TOPK: tl.constexpr, BLOCK: tl.constexpr, EB: tl.constexpr, HAS_COLD: tl.constexpr):
            i = tl.arange(0, BLOCK)
            m = i < N
            e = tl.load(ids_ptr + i, mask=m, other=0).to(tl.int32)
            e = tl.where((e < 0) | (e >= n_exp), n_exp, e)
            key = tl.where(m, e * BLOCK + i, (EB - 1) * BLOCK + i)
            sk = tl.sort(key)
            src = sk % BLOCK
            tl.store(tok_ptr + i, (src // TOPK).to(tl.int64), mask=m)
            w = tl.load(w_ptr + src, mask=m, other=0.0)
            tl.store(ws_ptr + i, w.to(tl.float16), mask=m)
            hist = tl.histogram(tl.where(m, e, EB - 1), EB)
            j = tl.arange(0, EB)
            jm = j <= n_exp
            c = hist.to(tl.int64)
            tl.store(cnt_ptr + j, c, mask=jm)
            if HAS_COLD:
                cm = tl.load(cold_ptr + j, mask=jm, other=0) != 0
                tl.store(cc_ptr + j, tl.where(cm, c, -c), mask=jm)
                tl.store(hot_ptr + j, tl.where(cm, -c, c), mask=jm)

        _DS41_PREP_KERNEL = _prep
    return _DS41_PREP_KERNEL


# Beam round 6 (2026-10-18): EXL3_PREP_IO=1 -- the same routing prep plus extra programs that write the fp16 copy of the
# activations (was x2d.contiguous().half()) and zero the fp32 MoE output (was torch.zeros) in the same launch, and int32 expert ids
# straight from the router (was topk_ids.to(torch.long)): 3 fewer glue kernels per MoE layer at decode.
_EXL3_PREP_IO = os.environ.get("EXL3_PREP_IO", "0") == "1"
_DS41_PREP2_KERNEL = None


def _ds41_prep2_kernel():
    global _DS41_PREP2_KERNEL
    if _DS41_PREP2_KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _prep2(ids_ptr, w_ptr, cold_ptr, cnt_ptr, tok_ptr, ws_ptr, hot_ptr, cc_ptr, N, n_exp, x_ptr, xh_ptr, out_ptr, XN, CH,
                   TOPK: tl.constexpr, BLOCK: tl.constexpr, EB: tl.constexpr, HAS_COLD: tl.constexpr, CB: tl.constexpr):
            pid = tl.program_id(0)
            if pid == 0:
                i = tl.arange(0, BLOCK)
                m = i < N
                e = tl.load(ids_ptr + i, mask=m, other=0).to(tl.int32)
                e = tl.where((e < 0) | (e >= n_exp), n_exp, e)
                key = tl.where(m, e * BLOCK + i, (EB - 1) * BLOCK + i)
                sk = tl.sort(key)
                src = sk % BLOCK
                tl.store(tok_ptr + i, (src // TOPK).to(tl.int64), mask=m)
                w = tl.load(w_ptr + src, mask=m, other=0.0)
                tl.store(ws_ptr + i, w.to(tl.float16), mask=m)
                hist = tl.histogram(tl.where(m, e, EB - 1), EB)
                j = tl.arange(0, EB)
                jm = j <= n_exp
                c = hist.to(tl.int64)
                tl.store(cnt_ptr + j, c, mask=jm)
                if HAS_COLD:
                    cm = tl.load(cold_ptr + j, mask=jm, other=0) != 0
                    tl.store(cc_ptr + j, tl.where(cm, c, -c), mask=jm)
                    tl.store(hot_ptr + j, tl.where(cm, -c, c), mask=jm)
            else:
                base = (pid - 1) * CH
                for o in range(0, CH, CB):
                    k = base + o + tl.arange(0, CB)
                    km = k < XN
                    xv = tl.load(x_ptr + k, mask=km, other=0.0)
                    tl.store(xh_ptr + k, xv.to(tl.float16), mask=km)
                    tl.store(out_ptr + k, tl.zeros((CB,), dtype=tl.float32), mask=km)

        _DS41_PREP2_KERNEL = _prep2
    return _DS41_PREP2_KERNEL


def _ds41_fused_prep2(ids, weights, n_exp, cold_mask, x2d):
    """_ds41_fused_prep + (out fp32 zeros, xh fp16 copy of x2d) from one launch, or None."""
    N = int(ids.numel())
    if N == 0 or N > 512 or n_exp + 1 > 510 or not x2d.is_contiguous():
        return None
    dev = ids.device
    tokens, hidden = int(x2d.shape[0]), int(x2d.shape[1])
    cnt = torch.empty(n_exp + 1, dtype=torch.long, device=dev)
    tok = torch.empty(N, dtype=torch.long, device=dev)
    ws = torch.empty(N, dtype=torch.float16, device=dev)
    has_cold = cold_mask is not None
    hot = torch.empty(n_exp + 1, dtype=torch.long, device=dev) if has_cold else cnt
    cc = torch.empty(n_exp + 1, dtype=torch.long, device=dev) if has_cold else cnt
    out = torch.empty(tokens, hidden, dtype=torch.float32, device=dev)
    xh = torch.empty(tokens, hidden, dtype=torch.float16, device=dev)
    XN = tokens * hidden; CH = 4096; P = (XN + CH - 1) // CH
    _ds41_prep2_kernel()[(1 + P,)](ids.reshape(-1), weights.reshape(-1), cold_mask if has_cold else cnt, cnt, tok, ws, hot, cc, N, n_exp,
                                   x2d, xh, out, XN, CH, TOPK=int(ids.shape[-1]), BLOCK=512, EB=512, HAS_COLD=has_cold, CB=1024, num_warps=4)
    return cnt, tok, ws, (cc if has_cold else None), (hot if has_cold else None), out, xh


def _ds41_fused_prep(ids, weights, n_exp, cold_mask):
    """-> (expert_count [n_exp+1] long, token_sorted long, weight_sorted half, cold_count, hot_count) or None."""
    N = int(ids.numel())
    if N == 0 or N > 512 or n_exp + 1 > 510:
        return None
    dev = ids.device
    cnt = torch.empty(n_exp + 1, dtype=torch.long, device=dev)
    tok = torch.empty(N, dtype=torch.long, device=dev)
    ws = torch.empty(N, dtype=torch.float16, device=dev)
    has_cold = cold_mask is not None
    hot = torch.empty(n_exp + 1, dtype=torch.long, device=dev) if has_cold else cnt
    cc = torch.empty(n_exp + 1, dtype=torch.long, device=dev) if has_cold else cnt
    _ds41_prep_kernel()[(1,)](ids.reshape(-1), weights.reshape(-1), cold_mask if has_cold else cnt, cnt, tok, ws, hot, cc, N, n_exp,
                             TOPK=int(ids.shape[-1]), BLOCK=512, EB=512, HAS_COLD=has_cold, num_warps=4)
    return cnt, tok, ws, (cc if has_cold else None), (hot if has_cold else None)


# Beam round 6 (2026-10-18): EXL3_XDENSE=1 -> decode-size (<= 16 rows) dense EXL3 projections (fused q/k/v/gate, o_proj,
# dense MLP) through the XMOE_EXT module's xdense_forward (kernels/xmoe_dense: flat persistent kernel, swapped-operand GEMM loop,
# output written straight into the final layout). Descriptors are built at weight-load time (never during graph capture); all
# layers share one scratch pair per device (layers run sequentially on one stream).
_XDENSE = os.environ.get("EXL3_XDENSE", "0") == "1"
_XDENSE_STATE = {}
_XD_TEMP_ELEMS = 4 * 16 * 20480     # n_src x 16 rows x in_features (fp16)
_XD_CTMP_ELEMS = 64 * 16 * 512      # jobs x 16 rows x slice width (fp16)


def _xdense_mod():
    m = _XDENSE_STATE.get("m", 0)
    if m == 0:
        import sys as _s
        name = os.environ.get("XMOE_EXT", "")
        mod = _s.modules.get(name)
        m = mod if (mod is not None and hasattr(mod, "xdense_forward")) else None
        _XDENSE_STATE["m"] = m
        logger.info("EXL3 xdense flat dense decode GEMM: %s" % (("ACTIVE via " + name) if m else "unavailable (XMOE_EXT module has no xdense_forward)"))
    return m


def _xdense_scratch(dev):
    sc = _XDENSE_STATE.get(("sc", dev))
    if sc is None:
        sc = _XDENSE_STATE[("sc", dev)] = (torch.empty(_XD_TEMP_ELEMS, dtype=torch.float16, device=dev),
                                           torch.empty(_XD_CTMP_ELEMS, dtype=torch.float16, device=dev),
                                           [torch.full((64,), m, dtype=torch.int32, device=dev) for m in range(17)])
    return sc


def _xdense_desc(linears):
    try:
        if not linears or any(l is None for l in linears):
            return None
        Ks = {int(l.K) for l in linears}; ins = {int(l.in_features) for l in linears}
        if Ks != {6} or len(ins) != 1 or not all(bool(l.mcg) and not bool(l.mul1) for l in linears):
            return None
        in_f = ins.pop(); widths = [int(l.out_features) for l in linears]
        W = 512 if all(w % 512 == 0 for w in widths) else (256 if all(w % 256 == 0 for w in widths) else 0)
        if not W or in_f % 128 or len(linears) * 16 * in_f > _XD_TEMP_ELEMS:
            return None
        J = sum(w // W for w in widths)
        if J > 64 or J * 16 * W > _XD_CTMP_ELEMS:
            return None
        dev = linears[0].trellis.device
        temp, ctmp, rows_tab = _xdense_scratch(dev)
        ap, bp, cp, bnf, sv, off = [], [], [], [], [], []
        col = 0; j = 0
        for i, (l, w) in enumerate(zip(linears, widths)):
            tr = l.trellis
            if tr.dim() != 3 or tr.shape[-1] != 16 * 6 or tr.dtype != torch.int16 or not tr.is_contiguous() or not l.svh.is_contiguous():
                return None
            for n0 in range(0, w, W):
                ap.append(temp.data_ptr() + i * 16 * in_f * 2)
                bp.append(tr.data_ptr() + (n0 // 16) * 16 * 6 * tr.element_size())
                cp.append(ctmp.data_ptr() + j * 16 * W * 2)
                bnf.append(w // 16); sv.append(l.svh.data_ptr() + n0 * l.svh.element_size()); off.append(col + n0); j += 1
            col += w
        L = lambda v, d: torch.tensor(v, dtype=d, device=dev)
        return {"in_f": in_f, "W": W, "total": col, "temp": temp, "rows": rows_tab,
                "suh": L([l.suh.data_ptr() for l in linears], torch.long), "a": L(ap, torch.long), "b": L(bp, torch.long),
                "c": L(cp, torch.long), "bnf": L(bnf, torch.int32), "svh": L(sv, torch.long), "off": L(off, torch.long)}
    except Exception as e:
        logger.warning_once("EXL3 xdense descriptor unavailable: %r" % (e,))
        return None


def _xdense_run(xd, x_fp16):
    m = _xdense_mod()
    rows = int(x_fp16.shape[0])
    if m is None or rows > 16 or int(x_fp16.shape[1]) != xd["in_f"]:
        return None
    out = torch.empty((rows, xd["total"]), dtype=x_fp16.dtype, device=x_fp16.device)
    m.xdense_forward(x_fp16, xd["suh"], xd["temp"], xd["a"], xd["b"], xd["c"], xd["bnf"], xd["rows"][rows], xd["svh"], out,
                     xd["off"], xd["total"], xd["W"], 6, 1)
    return out


def _fused_dense_build(layer, linears) -> None:
    layer._exl3_fd = None
    if _EXL3_FUSED_DENSE_ROWS <= 0 or len(linears) < 2 or any(l is None for l in linears):
        return
    if getattr(layer, "_exl3_linear_padded", False) or getattr(layer, "_exl3_linear_bf16_shards", []):
        return
    import math
    try:
        K = {int(l.K) for l in linears}; mcg = {bool(l.mcg) for l in linears}; mul1 = {bool(l.mul1) for l in linears}
        ins = {int(l.in_features) for l in linears}
        if len(K) != 1 or len(mcg) != 1 or len(mul1) != 1 or len(ins) != 1:
            return
        K = K.pop(); in_f = ins.pop()
        widths = [int(l.out_features) for l in linears]
        width = math.gcd(*widths)
        if width % 128 or width < 256:
            return
        total = sum(widths)
        tp, sp, srcoff, n0s, strides, srcs = [], [], [], [], [], []
        col = 0
        for i, l in enumerate(linears):
            tr = l.trellis
            if tr.dim() != 3 or tr.shape[-1] != 16 * K or tr.dtype != torch.int16 or not tr.is_contiguous() or not l.svh.is_contiguous():
                return
            for n0 in range(0, widths[i], width):
                tp.append(tr.data_ptr() + (n0 // 16) * 16 * K * tr.element_size())
                sp.append(l.svh.data_ptr() + n0 * l.svh.element_size())
                srcoff.append(col); n0s.append(n0)
                strides.append(widths[i])            # the kernel steps trellis tiles AND output rows by the source width
                srcs.append(i)
            col += widths[i]
        dev = linears[0].trellis.device
        n_sl = len(tp)
        layer._exl3_fd = {
            "K": K, "mcg": mcg.pop(), "mul1": mul1.pop(), "width": width, "total": total, "in_f": in_f,
            "n_src": len(linears), "n_sl": n_sl,
            "ptrs_trellis": torch.tensor(tp, dtype=torch.long, device=dev),
            "ptrs_svh": torch.tensor(sp, dtype=torch.long, device=dev),
            "ptrs_suh": torch.tensor([l.suh.data_ptr() for l in linears], dtype=torch.long, device=dev),
            "size_n": torch.full((n_sl,), width, dtype=torch.int32, device=dev),
            "n_stride": torch.tensor(strides, dtype=torch.int32, device=dev),
            "had_src": torch.tensor(srcs, dtype=torch.int32, device=dev),
            "srcoff": torch.tensor(srcoff, dtype=torch.long, device=dev),   # first column of the slice's source in the output
            "n0": torch.tensor(n0s, dtype=torch.long, device=dev),
            "widths": widths, "cols": [sum(widths[:i]) for i in range(len(widths))],
            "carrier": torch.empty((1, 1, width), dtype=torch.float16, device=dev),
        }
        logger.info_once("EXL3 fused dense projections ON (<= %d rows): e.g. %d shards %s -> %d slices of %d"
                         % (_EXL3_FUSED_DENSE_ROWS, len(linears), widths, n_sl, width))
    except Exception as e:
        logger.warning_once("EXL3 fused dense projections unavailable: %r" % (e,))
        layer._exl3_fd = None


def _fused_dense_forward(fd, x_fp16: torch.Tensor) -> torch.Tensor:
    import exllamav3_ext as ext
    rows = int(x_fp16.shape[0])
    x3 = x_fp16.view(1, rows, fd["in_f"])
    temp = torch.empty((fd["n_src"], rows, fd["in_f"]), dtype=torch.float16, device=x_fp16.device)
    # one buffer, each source's (rows, width_i) output contiguous at element offset rows * col_i
    buf = torch.empty((rows * fd["total"],), dtype=torch.float16, device=x_fp16.device)
    c_ptrs = (fd["srcoff"] * rows + fd["n0"]) * 2 + buf.data_ptr()
    ext.exl3_mgemm(x3, fd["ptrs_trellis"], fd["carrier"].expand(fd["n_sl"], rows, fd["width"]), fd["ptrs_suh"], temp,
                   fd["ptrs_svh"], None, None, fd["K"], -1, fd["mcg"], fd["mul1"], -1, -1, 0, 1,
                   fd["size_n"], c_ptrs, fd["n_stride"], fd["had_src"], fd["n_src"])
    return torch.cat([buf[rows * c: rows * (c + w)].view(rows, w) for c, w in zip(fd["cols"], fd["widths"])], dim=1)


# Beam FP8 prefill projections (2026-10-18). EXL3_FP8_PROJ=1: a dense EXL3 linear called with >= EXL3_FP8_MIN_ROWS rows
# (default auto: 256 with the fused f8rh weight kernel, 512 with the Triton fallback) runs on FP8 tensor cores instead of
# reconstruct -> fp16 cuBLAS GEMM per shard -> fp32 -> cat -> cast. Per call: every shard is reconstructed straight into ONE
# fp8 [N_total, K] buffer (all shards concatenated, K-major) by the fused kernel fp8proj/f8rh/f8rh.cu (exllamav3's
# reconstruct_had_kernel + an fp8 transposed store; EXL3_FP8_RECON=triton or a missing extension -> reconstruct_had_slice
# to fp16 [K, n] slices + a Triton scale/cast/transpose pass, bit-identical), each output channel scaled by a load-time
# constant (amax over K of that same reconstruct / 448, RN + satfinite); the activation is quantized per token (vLLM
# dynamic_per_token_scaled_fp8_quant, straight from bf16) and one CUTLASS sm120 scaled_mm (per-token x per-channel scales)
# writes the concatenated bf16 output. Nothing persistent but N_total fp32 scales per layer; the transient buffers are
# smaller than the fp16 path's (no fp32 shard outputs + cat). EXL3_FP8_SKIP=<substr,..> keeps matching layers on fp16
# (e.g. "o_proj" or "mlp."). Decode (<= EXL3_FUSED_DENSE_ROWS) and calls below the row threshold are untouched.
_EXL3_FP8_PROJ = os.environ.get("EXL3_FP8_PROJ", "0") == "1"
_EXL3_FP8_MIN_ROWS = int(os.environ.get("EXL3_FP8_MIN_ROWS", "0") or 0)   # 0 = auto: 256 with the fused f8rh weights, else 512
_EXL3_FP8_SLICE = int(os.environ.get("EXL3_FP8_SLICE", "4096") or 4096)
_EXL3_FP8_SKIP = tuple(s for s in os.environ.get("EXL3_FP8_SKIP", "").split(",") if s)
_EXL3_FP8_GEMM = os.environ.get("EXL3_FP8_GEMM", "cutlass")   # cutlass (vLLM ops.cutlass_scaled_mm) | torch (_scaled_mm rowwise)
_EXL3_FP8_RECON = os.environ.get("EXL3_FP8_RECON", "fused")   # fused (f8rh ext: reconstruct straight to fp8) | triton
_EXL3_FP8_EXT_DIR = os.environ.get("EXL3_FP8_EXT_DIR", "/opt/recipe/kernels/build/f8rh")
_DS41_F8_KERNEL = None
_FP8_MAX = 448.0
_FP8_LAYERS = 0
_F8RH = None
# EXL3_FP8_DTYPE=int8 (2026-10-18): W8A8 INT8 in a Hadamard-rotated basis instead of FP8 in the original basis (e4m3's 3-bit
# mantissa = ~2.6 % RMS error per operand; int8 on incoherent data ~0.9 %). Activations: xh = x diag(suh_0) H/sqrt(128) per
# 128-block (suh_0 = first shard's input scales; one Triton kernel, fp16 x (suh-scaled +-1 H) dots, per-token amax pass +
# quantize pass); weights per shard i: Hn diag(suh_i/suh_0) Hn W_hat Hn diag(svh_i) (x8rh kernel, had_k 0/2; = W_orig left-
# rotated so x W_orig = xh W'), int8 per output channel (amax from the same kernel at load); cuBLASLt int8 GEMM (torch._int_mm)
# + Triton per-token x per-channel scale epilogue (vLLM's cutlass_scaled_mm has no int8 on SM120).
_EXL3_FP8_DTYPE = os.environ.get("EXL3_FP8_DTYPE", "fp8")
_EXL3_X8_EXT_DIR = os.environ.get("EXL3_X8_EXT_DIR", "/opt/recipe/kernels/build/x8rh")
_X8RH = None
_DS41_HQ_KERNEL = None
_HQ_H = {}


def _x8rh():
    global _X8RH
    if _X8RH is None:
        _X8RH = False
        try:
            import importlib
            import sys as _sys
            if _EXL3_X8_EXT_DIR not in _sys.path:
                _sys.path.insert(0, _EXL3_X8_EXT_DIR)
            _X8RH = importlib.import_module("x8rh")
        except Exception as e:
            logger.warning("EXL3 INT8 projections: x8rh extension unavailable (%r)" % (e,))
    return _X8RH or None


def _ds41_hq_kernel():
    global _DS41_HQ_KERNEL
    if _DS41_HQ_KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=["M"])   # no re-JIT for row counts that are not multiples of 16
        def _had_quant_i8(x_ptr, suh_ptr, h_ptr, q_ptr, s_ptr, M, K, stride_x, stride_q, BM: tl.constexpr):
            # per 128-block: xh = (x . suh) @ H / sqrt(128) (H = Sylvester +-1); per-row amax pass, then RN int8 quantize pass
            pid = tl.program_id(0)
            rm = pid * BM + tl.arange(0, BM)
            mm = rm < M
            rc = tl.arange(0, 128)
            H = tl.load(h_ptr + rc[:, None] * 128 + rc[None, :])
            amax = tl.zeros([BM], dtype=tl.float32)
            for kb in range(0, K, 128):
                x = tl.load(x_ptr + rm[:, None].to(tl.int64) * stride_x + kb + rc[None, :], mask=mm[:, None], other=0.0).to(tl.float16)
                su = tl.load(suh_ptr + kb + rc)
                y = tl.dot(x, H * su[:, None])
                amax = tl.maximum(amax, tl.max(tl.abs(y), axis=1))
            amax = amax * 0.08838834764831845
            scale = tl.maximum(amax, 1e-12) / 127.0
            inv = 0.08838834764831845 / scale
            for kb in range(0, K, 128):
                x = tl.load(x_ptr + rm[:, None].to(tl.int64) * stride_x + kb + rc[None, :], mask=mm[:, None], other=0.0).to(tl.float16)
                su = tl.load(suh_ptr + kb + rc)
                y = tl.dot(x, H * su[:, None]) * inv[:, None]
                y = tl.where(y >= 0, y + 0.5, y - 0.5)
                y = tl.minimum(tl.maximum(y, -127.0), 127.0)
                tl.store(q_ptr + rm[:, None].to(tl.int64) * stride_q + kb + rc[None, :], y.to(tl.int32).to(tl.int8), mask=mm[:, None])
            tl.store(s_ptr + rm, scale, mask=mm)

        _DS41_HQ_KERNEL = _had_quant_i8
    return _DS41_HQ_KERNEL


def _had_quant_i8(x2d: torch.Tensor, suh: torch.Tensor):
    dev = x2d.device
    H = _HQ_H.get(dev)
    if H is None:
        i = torch.arange(128, device=dev)
        pc = torch.zeros(128, 128, dtype=torch.int64, device=dev)
        a = i[:, None] & i[None, :]
        for b in range(7):
            pc += (a >> b) & 1
        H = _HQ_H[dev] = (1 - 2 * (pc & 1)).to(torch.float16).contiguous()
    M, K = int(x2d.shape[0]), int(x2d.shape[1])
    q = torch.empty((M, K), dtype=torch.int8, device=dev)
    s = torch.empty((M, 1), dtype=torch.float32, device=dev)
    BM = 16   # 16 rows per program: 256 programs at 4096 rows (64 rows/program left 2/3 of the SMs idle: 157 -> ? us)
    _ds41_hq_kernel()[(triton_cdiv(M, BM),)](x2d, suh, H, q, s, M, K, x2d.stride(0), q.stride(0), BM=BM, num_warps=4)
    return q, s


def triton_cdiv(a, b):
    return (a + b - 1) // b


_DS41_I32_KERNEL = None
_EXL3_I8_NCHUNK = int(os.environ.get("EXL3_I8_NCHUNK", "8192") or 8192)   # columns per int32 accumulator chunk (memory cap)


def _ds41_i32_kernel():
    global _DS41_I32_KERNEL
    if _DS41_I32_KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=["M", "N"])
        def _i32_scale(a_ptr, sa_ptr, sb_ptr, y_ptr, M, N, stride_a, stride_y, BM: tl.constexpr, BN: tl.constexpr):
            rm = tl.program_id(0) * BM + tl.arange(0, BM)
            rn = tl.program_id(1) * BN + tl.arange(0, BN)
            m = (rm[:, None] < M) & (rn[None, :] < N)
            acc = tl.load(a_ptr + rm[:, None].to(tl.int64) * stride_a + rn[None, :], mask=m, other=0).to(tl.float32)
            sa = tl.load(sa_ptr + rm, mask=rm < M, other=0.0)
            sb = tl.load(sb_ptr + rn, mask=rn < N, other=0.0)
            tl.store(y_ptr + rm[:, None].to(tl.int64) * stride_y + rn[None, :], (acc * sa[:, None] * sb[None, :]).to(y_ptr.dtype.element_ty), mask=m)

        _DS41_I32_KERNEL = _i32_scale
    return _DS41_I32_KERNEL


def _int8_gemm(xq, xs, w8, scale, out_dtype) -> torch.Tensor:
    """y = (xq @ w8^T) * xs * scale -> out_dtype. vLLM's cutlass_scaled_mm refuses int8 on SM120, so: cuBLASLt int8 GEMM
    (torch._int_mm, int32 out, ~520 TOPS here = the fp8 rate) per column chunk + one Triton scale/cast pass per chunk."""
    M, N = int(xq.shape[0]), int(w8.shape[0])
    y = torch.empty((M, N), dtype=out_dtype, device=xq.device)
    xs1 = xs.reshape(-1)
    for n0 in range(0, N, _EXL3_I8_NCHUNK):
        n1 = min(N, n0 + _EXL3_I8_NCHUNK)
        acc = torch._int_mm(xq, w8[n0:n1].t())
        BM, BN = 64, 128
        _ds41_i32_kernel()[(triton_cdiv(M, BM), triton_cdiv(n1 - n0, BN))](
            acc, xs1, scale[n0:n1], y[:, n0:n1], M, n1 - n0, acc.stride(0), y.stride(0), BM=BM, BN=BN, num_warps=4)
    return y


def _f8rh():
    """The fused reconstruct -> fp8 [N, K] extension (fp8proj/f8rh/f8rh.cu), or None (-> Triton convert path)."""
    global _F8RH
    if _F8RH is None:
        _F8RH = False
        if _EXL3_FP8_RECON == "fused":
            try:
                import importlib
                import sys as _sys
                if _EXL3_FP8_EXT_DIR not in _sys.path:
                    _sys.path.insert(0, _EXL3_FP8_EXT_DIR)
                _F8RH = importlib.import_module("f8rh")
            except Exception as e:
                logger.warning("EXL3 FP8: fused reconstruct extension unavailable (%r); using the Triton convert" % (e,))
    return _F8RH or None


def _ds41_f8_kernel():
    global _DS41_F8_KERNEL
    if _DS41_F8_KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _w16_to_f8t(w_ptr, inv_ptr, o_ptr, stride_w, stride_o, BK: tl.constexpr, BN: tl.constexpr):
            # w: fp16 [K, n] row-major (stride_w), inv: fp32 [n], o: fp8 [n, K] row-major (stride_o). K, n multiples of BK/BN.
            pn = tl.program_id(0)
            pk = tl.program_id(1)
            rk = pk * BK + tl.arange(0, BK)
            rn = pn * BN + tl.arange(0, BN)
            w = tl.load(w_ptr + rk[:, None].to(tl.int64) * stride_w + rn[None, :])
            s = tl.load(inv_ptr + rn)
            v = w.to(tl.float32) * s[None, :]
            v = tl.minimum(tl.maximum(v, -448.0), 448.0)
            q = tl.trans(v.to(tl.float8e4nv))
            tl.store(o_ptr + rn[:, None].to(tl.int64) * stride_o + rk[None, :], q)

        _DS41_F8_KERNEL = _w16_to_f8t
    return _DS41_F8_KERNEL


def _f8_convert(w16: torch.Tensor, inv: torch.Tensor, out: torch.Tensor) -> None:
    """w16 fp16 [K, n] (row stride w16.stride(0)) -> out fp8 [n, K] rows (row stride out.stride(0)), column j scaled by inv[j]."""
    K, n = int(w16.shape[0]), int(w16.shape[1])
    BK, BN = 64, 64
    _ds41_f8_kernel()[(n // BN, K // BK)](w16, inv, out, w16.stride(0), out.stride(0), BK=BK, BN=BN, num_warps=4)


def _fp8_proj_build(layer, linears) -> None:
    layer._exl3_f8 = None
    if not _EXL3_FP8_PROJ or not linears or any(l is None for l in linears):
        return
    if getattr(layer, "_exl3_linear_padded", False) or getattr(layer, "_exl3_linear_bf16_shards", []):
        return
    name = str(getattr(layer, "_exl3_prefix", None) or getattr(layer, "prefix", None) or "")
    if any(s in name for s in _EXL3_FP8_SKIP):
        return
    try:
        import exllamav3_ext as ext
        ins = {int(l.in_features) for l in linears}
        if len(ins) != 1:
            return
        K = ins.pop()
        widths = [int(l.out_features) for l in linears]
        if K % 128 or any(w % 128 for w in widths):
            return
        dev = linears[0].trellis.device
        if _EXL3_FP8_DTYPE == "int8":
            _int8_proj_build(layer, linears, K, widths, name, dev)
            return
        amax = []
        for l, n in zip(linears, widths):
            for n0 in range(0, n, _EXL3_FP8_SLICE):
                n1 = min(n, n0 + _EXL3_FP8_SLICE)
                w16 = torch.empty((K, n1 - n0), dtype=torch.float16, device=dev)
                ext.reconstruct_had_slice(w16, l.trellis, l.suh, l.svh[n0:], l.K, l.mcg, l.mul1, n0)
                amax.append(w16.abs().amax(dim=0).float())
                del w16
        amax = torch.cat(amax)
        scale = (amax / _FP8_MAX).clamp(min=1e-12)
        shards, col = [], 0
        for l, n in zip(linears, widths):
            shards.append((l, col, n))
            col += n
        layer._exl3_f8 = {
            "K": K, "N": col, "shards": shards,
            "scale": scale.contiguous(),                         # [N] fp32 (cutlass per-channel / torch rowwise view (1, N))
            "inv": (1.0 / scale).contiguous(),
            "max_slice": min(max(widths), _EXL3_FP8_SLICE),
            "min_rows": _EXL3_FP8_MIN_ROWS or (256 if _f8rh() is not None else 512),
        }
        global _FP8_LAYERS
        _FP8_LAYERS += 1
        if _FP8_LAYERS == 1:
            logger.info("EXL3 FP8 prefill projections ON (>= %d rows, gemm %s, weights %s, skip %s): first %s K=%d N=%d"
                        % (layer._exl3_f8["min_rows"], _EXL3_FP8_GEMM, "fused-f8rh" if _f8rh() is not None else "triton",
                           list(_EXL3_FP8_SKIP), name, K, col))
    except Exception as e:
        logger.warning_once("EXL3 FP8 prefill projections unavailable: %r" % (e,))
        layer._exl3_f8 = None


def _int8_proj_build(layer, linears, K, widths, name, dev) -> None:
    x8 = _x8rh()
    if x8 is None:
        return
    ref = linears[0].suh.contiguous()
    shards, amaxs, col = [], [], 0
    for l, n in zip(linears, widths):
        if l is linears[0] or torch.equal(l.suh, ref):
            had_k, ratio = 0, ref
        else:
            had_k, ratio = 2, (l.suh.float() / ref.float()).half().contiguous()
        am = torch.zeros(n, dtype=torch.float32, device=dev)
        x8.reconstruct_x8t(am, l.trellis, l.suh, l.svh, am, ratio, l.K, l.mcg, l.mul1, 0, 2, had_k, K)
        amaxs.append(am)
        shards.append((l, col, n, had_k, ratio))
        col += n
    amax = torch.cat(amaxs)
    scale = (amax / 127.0).clamp(min=1e-12)
    global _FP8_LAYERS
    _FP8_LAYERS += 1
    layer._exl3_f8 = {"K": K, "N": col, "shards": shards, "int8": True, "xsuh": ref,
                      "scale": scale.contiguous(), "inv": (1.0 / scale).contiguous(),
                      "min_rows": _EXL3_FP8_MIN_ROWS or 256}
    if _FP8_LAYERS == 1:
        logger.info("EXL3 INT8 (Hadamard-rotated W8A8) prefill projections ON (>= %d rows, skip %s): first %s K=%d N=%d shards had_k %s"
                    % (layer._exl3_f8["min_rows"], list(_EXL3_FP8_SKIP), name, K, col, [sh[3] for sh in shards]))


def _int8_weight(f8, device) -> torch.Tensor:
    x8 = _x8rh()
    w8 = torch.empty((f8["N"], f8["K"]), dtype=torch.int8, device=device)
    inv = f8["inv"]
    for l, off, n, had_k, ratio in f8["shards"]:
        x8.reconstruct_x8t(w8[off: off + n], l.trellis, l.suh, l.svh, inv[off: off + n], ratio, l.K, l.mcg, l.mul1, 0, 1, had_k, 0)
    return w8


def _fp8_weight(f8, device) -> torch.Tensor:
    """Reconstruct all shards of a layer into one fp8 [N_total, K] buffer (per-channel scaled)."""
    import exllamav3_ext as ext
    K, N = f8["K"], f8["N"]
    w8 = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=device)
    inv = f8["inv"]
    fx = _f8rh()
    if fx is not None:
        for l, off, n in f8["shards"]:
            fx.reconstruct_had_f8t(w8[off: off + n], l.trellis, l.suh, l.svh, inv[off: off + n], l.K, l.mcg, l.mul1, 0)
        return w8
    tmp = torch.empty((K * f8["max_slice"],), dtype=torch.float16, device=device)
    for l, off, n in f8["shards"]:
        for n0 in range(0, n, _EXL3_FP8_SLICE):
            n1 = min(n, n0 + _EXL3_FP8_SLICE)
            w16 = tmp[: K * (n1 - n0)].view(K, n1 - n0)
            ext.reconstruct_had_slice(w16, l.trellis, l.suh, l.svh[n0:], l.K, l.mcg, l.mul1, n0)
            _f8_convert(w16, inv[off + n0: off + n1], w8[off + n0: off + n1])
    return w8


def _fp8_gemm(xq, xs, w8, f8, out_dtype) -> torch.Tensor:
    if _EXL3_FP8_GEMM == "torch":
        return torch._scaled_mm(xq, w8.t(), scale_a=xs, scale_b=f8["scale"].view(1, -1), out_dtype=out_dtype)
    from vllm import _custom_ops as ops
    return ops.cutlass_scaled_mm(xq, w8.t(), xs, f8["scale"], out_dtype)


_FP8_CALLED = False


def _fp8_proj_forward(f8, x2d: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    from vllm import _custom_ops as ops
    global _FP8_CALLED
    if not _FP8_CALLED:
        _FP8_CALLED = True
        logger.info("EXL3 FP8 prefill projection first call: rows %d K %d N %d (%d layers converted)"
                    % (int(x2d.shape[0]), f8["K"], f8["N"], _FP8_LAYERS))
    gemm_dtype = out_dtype if out_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    if f8.get("int8"):
        xq, xs = _had_quant_i8(x2d.contiguous(), f8["xsuh"])
        w8 = _int8_weight(f8, x2d.device)
        y = _int8_gemm(xq, xs, w8, f8["scale"], gemm_dtype)
        return y if y.dtype == out_dtype else y.to(out_dtype)
    xq, xs = ops.scaled_fp8_quant(x2d.contiguous(), use_per_token_if_dynamic=True)
    w8 = _fp8_weight(f8, x2d.device)
    y = _fp8_gemm(xq, xs, w8, f8, gemm_dtype)
    return y if y.dtype == out_dtype else y.to(out_dtype)


def _dense_forward(linear, x_fp16: torch.Tensor) -> torch.Tensor:
    """Dense EXL3 forward with the wedge-prone row range kept off the cooperative GEMM.

    exllamav3 dispatches by row count: up to 2 rows run the non-cooperative GEMV
    (exl3_gemv_int8; the QTIP gemv needs K in 2..4 so it never applies to K=5),
    3..144 rows run the cooperative trellis GEMM (cudaLaunchCooperativeKernel,
    grid barriers over a shared lock buffer), and above 144 rows LinearEXL3
    reconstructs the weight and runs hgemm. On the vLLM nightly V2 model runner
    the cooperative GEMM wedged the engine on every 33..144-token prefill and,
    through those prefills, every long MTP run. Routing rows >= 17 through the
    reconstruct path removed the wedge: a 4-worker MTP k=2 stress that wedged
    the baseline in 161 s ran clean for 45 minutes (1085 requests) with decode
    speed unchanged. Rows 3..16 (single-request MTP steps and small batches)
    keep exllamav3's dispatch; that range ran clean in the same 45 minutes and
    the reconstruct path would cost about 10x per call there.

    VLLM_EXL3_RECONSTRUCT_MIN_ROWS moves the threshold (17 by default);
    VLLM_EXL3_COOP_GEMM=1 restores the old dispatch for A/B runs.
    """
    rows = int(x_fp16.shape[0])
    if (not _EXL3_COOP_GEMM) and _EXL3_RECON_MIN_ROWS <= rows <= _EXL3_RECONSTRUCT_THRESHOLD:
        return linear.forward(x_fp16, {"reconstruct": True}, out_dtype=torch.float32)
    return linear.forward(x_fp16, {}, out_dtype=torch.float32)


class Exl3LinearMethod(LinearMethodBase):
    """Non-routed (dense) EXL3 linear method for QKV/MLP dense projections.

    This method handles trellis/suh/svh/mcg parameters for non-routed dense
    linear layers, building LinearEXL3 objects after weight loading and applying
    them with proper TP slicing and shard concatenation.
    """

    def __init__(self, quant_config: Exl3Config, bits: int | None = None) -> None:
        self.quant_config = quant_config
        self.bits = int(bits) if bits is not None else quant_config.bits
        self._logged = False

    def create_weights(
        self,
        layer,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        from vllm.model_executor.layers.linear import (
            ColumnParallelLinear,
            RowParallelLinear,
            QKVParallelLinear,
            MergedColumnParallelLinear,
        )
        from vllm.distributed import get_tensor_model_parallel_world_size

        # Determine layer type and shard behavior
        n_shards = len(output_partition_sizes)
        is_row_parallel = isinstance(layer, RowParallelLinear)
        is_col_parallel = isinstance(layer, ColumnParallelLinear)
        is_qkv_parallel = isinstance(layer, QKVParallelLinear)
        is_merged_col_parallel = isinstance(layer, MergedColumnParallelLinear)

        # For column-parallel: output dimension is sharded (each shard has different outputs)
        # For row-parallel: input dimension is sharded (each shard has same input, different outputs)
        if is_row_parallel:
            # Input is partitioned across ranks, each rank gets full input height
            in_per_partition = input_size_per_partition
        else:
            # Column-parallel or unsharded: each rank gets full input
            in_per_partition = input_size_per_partition

        # Get bf16_shards from config (may be empty)
        bf16_shards = self.quant_config._bf16_shards_for(getattr(layer, "prefix", ""))
        if bf16_shards:
            _, tp_size = _resolve_tp_geometry(layer)
            if tp_size > 1:
                raise RuntimeError(
                    f"EXL3 bf16 shards are not supported with TP size > 1; tp_size={tp_size}"
                )

        # K words per shard
        k_words = self.bits * 16

        # EXL3 pads both matrix dims to multiples of 128 (zeros at the end;
        # padded output columns carry svh = 0, padded input rows only see
        # zero-extended inputs). Allocate the padded geometry, load the
        # checkpoint tensors whole, and pad / trim activations in apply().
        true_in = int(in_per_partition)
        true_out_sizes = [int(s) for s in output_partition_sizes]
        in_per_partition = _exl3_pad128(true_in)
        output_partition_sizes = [_exl3_pad128(s) for s in true_out_sizes]
        padded = in_per_partition != true_in or output_partition_sizes != true_out_sizes
        if padded and (bf16_shards or n_shards > 1):
            raise NotImplementedError(
                "EXL3 padded linear geometry is supported for single-shard layers "
                f"without bf16 shards only: in={true_in} out={true_out_sizes}"
            )
        if padded:
            _, _pad_tp = _resolve_tp_geometry(layer)
            if int(_pad_tp) > 1:
                raise NotImplementedError(
                    "EXL3 padded linear geometry requires tensor parallel size 1"
                )
            # vLLM registers the bias after create_weights with this instance's
            # weight_loader; a padded checkpoint bias is trimmed to the true size.
            _orig_loader = layer.weight_loader

            def _bias_trim_loader(param, loaded_weight, *args, **kwargs):
                if param.dim() == 1 and int(loaded_weight.shape[0]) > int(param.shape[0]):
                    loaded_weight = loaded_weight[: int(param.shape[0])]
                return _orig_loader(param, loaded_weight, *args, **kwargs)

            layer.weight_loader = _bias_trim_loader

        # Validate tile alignment for all shards
        for i, out_size in enumerate(output_partition_sizes):
            if in_per_partition % 16 or out_size % 16:
                raise ValueError(
                    f"EXL3 trellis tiles are 16-wide; "
                    f"shard {i}: in={in_per_partition} out={out_size}"
                )

        in_tiles = in_per_partition // 16
        out_tiles_list = [s // 16 for s in output_partition_sizes]
        total_out_tiles = sum(out_tiles_list)

        # Allocate fused trellis covering all shards (dim1 will be narrow per-shard)
        trellis_param = Parameter(
            torch.empty(in_tiles, total_out_tiles, k_words, dtype=torch.int16),
            requires_grad=False,
        )
        # Per-shard suh (one per shard, each covers this rank's input partition)
        suh_param = Parameter(
            torch.empty(n_shards, in_per_partition, dtype=torch.float16),
            requires_grad=False,
        )
        # Per-shard svh (one per shard, concatenated)
        svh_param = Parameter(
            torch.empty(sum(output_partition_sizes), dtype=torch.float16),
            requires_grad=False,
        )
        # Per-shard mcg and mul1 markers (both registered, one will be nonzero)
        mcg_param = Parameter(
            torch.zeros(n_shards, 1, dtype=torch.int32),
            requires_grad=False,
        )
        mul1_param = Parameter(
            torch.zeros(n_shards, 1, dtype=torch.int32),
            requires_grad=False,
        )

        # Staging parameter for bf16 shards: rows are concatenated bf16 weights
        bf16_rows = sum(output_partition_sizes[i] for i in bf16_shards)
        weight_param = Parameter(
            torch.empty(bf16_rows, in_per_partition, dtype=params_dtype),
            requires_grad=False,
        )

        layer.register_parameter("trellis", trellis_param)
        layer.register_parameter("suh", suh_param)
        layer.register_parameter("svh", svh_param)
        layer.register_parameter("mcg", mcg_param)
        layer.register_parameter("mul1", mul1_param)
        layer.register_parameter("weight", weight_param)

        # Custom weight loader
        extra = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader"}
        set_weight_attrs(trellis_param, extra)
        set_weight_attrs(suh_param, extra)
        set_weight_attrs(svh_param, extra)
        set_weight_attrs(mcg_param, extra)
        set_weight_attrs(mul1_param, extra)
        set_weight_attrs(weight_param, extra)

        # vLLM calls ``weight_loader(param, loaded_weight[, shard_id])`` and
        # never passes the checkpoint name, so bind the tensor kind per param.
        for suffix, p in (
            ("trellis", trellis_param),
            ("suh", suh_param),
            ("svh", svh_param),
            ("mcg", mcg_param),
            ("mul1", mul1_param),
        ):
            p.weight_loader = self._make_weight_loader(
                suffix,
                n_shards,
                output_partition_sizes,
                is_row_parallel,
                bf16_shards,
                layer,
                is_qkv_parallel,
            )
        weight_param.weight_loader = self._make_weight_loader(
            "weight",
            n_shards,
            output_partition_sizes,
            is_row_parallel,
            bf16_shards,
            layer,
            is_qkv_parallel,
        )

        # Store metadata
        layer._exl3_linear_n_shards = n_shards
        layer._exl3_linear_output_partition_sizes = output_partition_sizes
        layer._exl3_linear_input_size_per_partition = in_per_partition
        layer._exl3_linear_is_row_parallel = is_row_parallel
        layer._exl3_linear_is_qkv = is_qkv_parallel
        layer._exl3_linear_is_merged = is_merged_col_parallel
        layer._exl3_linear_bf16_shards = bf16_shards
        layer._exl3_linear_padded = padded
        layer._exl3_linear_true_in = true_in
        layer._exl3_linear_true_out = true_out_sizes

    def _make_weight_loader(
        self,
        suffix,
        n_shards,
        output_partition_sizes,
        is_row_parallel,
        bf16_shards,
        layer=None,
        is_qkv_parallel=False,
    ):
        """Create a weight_loader closure for EXL3 linear parameters."""

        def weight_loader(
            param: Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: str | int | None = None,
        ) -> None:
            tp_rank, tp_size = _resolve_tp_geometry(layer, param)

            # One checkpoint tensor may span several consecutive shards; vLLM's
            # WeightsMapper says so with a tuple of shard ids (Qwen3.5/4
            # in_proj_qkv -> in_proj_qkvz shards (0, 1, 2)). Split it along the
            # output dimension at the shard boundaries and load each piece.
            span_ids = None
            if isinstance(loaded_shard_id, (tuple, list)):
                span_ids = [int(i) for i in loaded_shard_id]
            elif loaded_shard_id is None and n_shards > 1:
                # Already-fused checkpoint tensor on a merged linear: an
                # output-sized tensor covering every shard is split; per-input
                # tensors and markers apply to every shard.
                if suffix in ("suh", "mcg", "mul1"):
                    span_ids = list(range(n_shards))
                else:
                    loaded_out = (
                        int(loaded_weight.shape[1]) * 16
                        if suffix == "trellis"
                        else int(loaded_weight.shape[0])
                    )
                    if loaded_out == sum(output_partition_sizes) and loaded_out != int(
                        output_partition_sizes[0]
                    ):
                        span_ids = list(range(n_shards))
            if span_ids is not None:
                ids = span_ids
                if (
                    not ids
                    or ids != list(range(ids[0], ids[0] + len(ids)))
                    or ids[-1] >= n_shards
                ):
                    raise ValueError(
                        f"EXL3 linear: unsupported shard id span {loaded_shard_id} "
                        f"for n_shards={n_shards}"
                    )
                if suffix in ("suh", "mcg", "mul1"):
                    for i in ids:
                        weight_loader(param, loaded_weight, i)
                    return
                loaded_out = (
                    int(loaded_weight.shape[1]) * 16
                    if suffix == "trellis"
                    else int(loaded_weight.shape[0])
                )
                span = sum(output_partition_sizes[i] for i in ids)
                if loaded_out != span:
                    raise RuntimeError(
                        f"EXL3 linear load: {suffix} tensor covers {loaded_out} outputs "
                        f"but shards {ids} total {span}"
                    )
                start = 0
                for i in ids:
                    size = output_partition_sizes[i]
                    if suffix == "trellis":
                        piece = loaded_weight[:, start // 16 : (start + size) // 16, :]
                    else:
                        piece = loaded_weight[start : start + size]
                    weight_loader(param, piece, i)
                    start += size
                return

            # Map shard_id to shard index
            shard_idx = 0
            if loaded_shard_id is not None:
                if isinstance(loaded_shard_id, str):
                    # "q", "k", "v" for QKV layers
                    shard_map = {"q": 0, "k": 1, "v": 2}
                    if loaded_shard_id not in shard_map:
                        raise ValueError(
                            f"unknown shard_id={loaded_shard_id} for EXL3 linear"
                        )
                    shard_idx = shard_map[loaded_shard_id]
                elif isinstance(loaded_shard_id, int):
                    shard_idx = loaded_shard_id
            if shard_idx >= n_shards:
                raise ValueError(
                    f"shard_idx={shard_idx} out of range for n_shards={n_shards}"
                )

            # Special handling for weight (bf16 staging) and markers
            if suffix in ("weight", "mcg", "mul1"):
                # Weight parameter: only load bf16 shards, discard EXL3 shards
                if suffix == "weight":
                    # Check shape matches the expected shard size
                    expected_out = output_partition_sizes[shard_idx]
                    expected_in = param.shape[1]
                    loaded = loaded_weight.detach().contiguous()
                    loaded_shape = loaded.shape
                    if is_qkv_parallel and not is_row_parallel:
                        total_out = int(loaded_shape[0])
                        shard_tp_size = max(1, total_out // expected_out)
                        shard_tp_rank = tp_rank // max(1, tp_size // shard_tp_size)
                    else:
                        shard_tp_size = tp_size
                        shard_tp_rank = tp_rank
                    if tuple(loaded_shape) == (expected_out, expected_in):
                        tp_sharded = loaded
                    else:
                        # Row-parallel input is sharded on dim 1; column-parallel
                        # output is sharded on dim 0.
                        slice_dim = 1 if is_row_parallel else 0
                        tp_sharded = _narrow_tp(
                            loaded,
                            slice_dim,
                            shard_tp_rank,
                            shard_tp_size,
                        )
                    if tuple(tp_sharded.shape) != (expected_out, expected_in):
                        raise RuntimeError(
                            f"EXL3 weight load shape mismatch shard={shard_idx}: "
                            f"expected ({expected_out},{expected_in}) but got {tuple(loaded.shape)} "
                            f"(after TP: {tuple(tp_sharded.shape)})"
                        )
                    # If this shard is in bf16_shards, copy; otherwise discard
                    if shard_idx in bf16_shards:
                        bf16_idx = bf16_shards.index(shard_idx)
                        bf16_row_start = sum(output_partition_sizes[i] for i in bf16_shards[:bf16_idx])
                        bf16_row_end = bf16_row_start + expected_out
                        param.data[bf16_row_start:bf16_row_end].copy_(tp_sharded)
                    # else: discard this EXL3 shard's stale BF16 weight
                    return
                else:
                    # Marker (mcg or mul1): store the value (will be 0 if marker not present)
                    dest = param.data[shard_idx]
                    if tuple(dest.shape) != (1,):
                        raise RuntimeError(
                            f"EXL3 {suffix} marker shape mismatch: expected (1,) got {tuple(dest.shape)}"
                        )
                    loaded_val = loaded_weight.detach().item() if loaded_weight.numel() > 0 else 0
                    dest[0] = int(loaded_val)
                    return

            # Normal EXL3 suffix handling (trellis, suh, svh)
            loaded = loaded_weight.detach().contiguous()

            expected_out = output_partition_sizes[shard_idx]
            if is_qkv_parallel and not is_row_parallel:
                total_out = (
                    int(loaded.shape[1]) * 16
                    if suffix == "trellis"
                    else int(loaded.shape[0])
                )
                shard_tp_size = max(1, total_out // expected_out)
                shard_tp_rank = tp_rank // max(1, tp_size // shard_tp_size)
            else:
                shard_tp_size = tp_size
                shard_tp_rank = tp_rank

            # Apply TP slicing based on layer type
            if is_row_parallel:
                # Row-parallel: input is sharded, trellis dim 0 and suh dim 0
                sharded = shard_exl3_row(loaded, suffix, tp_rank, tp_size)
            else:
                # Column-parallel: output is sharded, trellis dim 1 and svh dim 0
                sharded = shard_exl3_col(
                    loaded, suffix, shard_tp_rank, shard_tp_size
                )

            # Copy into the right location
            if suffix == "trellis":
                # Trellis is fused; narrow dim1 for this shard
                out_tiles_start = sum(s // 16 for s in output_partition_sizes[:shard_idx])
                out_tiles_end = out_tiles_start + output_partition_sizes[shard_idx] // 16
                dest = param.data[:, out_tiles_start:out_tiles_end, :]
            elif suffix == "suh":
                # Suh per-shard
                dest = param.data[shard_idx]
            elif suffix == "svh":
                # Svh is concatenated; slice for this shard
                out_start = sum(output_partition_sizes[:shard_idx])
                out_end = out_start + output_partition_sizes[shard_idx]
                dest = param.data[out_start:out_end]
            else:
                raise ValueError(f"unknown EXL3 suffix={suffix}")

            if tuple(dest.shape) != tuple(sharded.shape):
                raise RuntimeError(
                    f"EXL3 linear load shape mismatch shard={shard_idx} "
                    f"suffix={suffix}: dest {tuple(dest.shape)} != "
                    f"loaded {tuple(sharded.shape)}"
                )
            dest.copy_(sharded)

        return weight_loader

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not hasattr(layer, "trellis"):
            return

        # Get bf16 shards and verify exactly one marker per EXL3 shard
        n_shards = int(layer._exl3_linear_n_shards)
        output_sizes = layer._exl3_linear_output_partition_sizes
        bf16_shards = getattr(layer, "_exl3_linear_bf16_shards", [])

        mcg_vals = layer.mcg.reshape(-1)
        mul1_vals = layer.mul1.reshape(-1)

        for i in range(n_shards):
            # Skip marker checks for bf16 shards - they don't use LinearEXL3
            if i in bf16_shards:
                continue
            mcg_is_set = mcg_vals[i].item() != 0
            mul1_is_set = mul1_vals[i].item() != 0
            if mcg_is_set and mul1_is_set:
                raise RuntimeError(
                    f"EXL3 linear shard {i}: both mcg and mul1 markers are set; "
                    f"exactly one codebook marker must be present"
                )
            if not mcg_is_set and not mul1_is_set:
                raise RuntimeError(
                    f"EXL3 linear shard {i}: neither mcg nor mul1 marker is set; "
                    f"exactly one codebook marker must be present"
                )
            # Verify marker value
            if mcg_is_set and mcg_vals[i].item() != MCG_MARKER_SIGNED_INT32:
                raise RuntimeError(
                    f"EXL3 linear shard {i}: mcg marker is {mcg_vals[i].item()}, "
                    f"expected {MCG_MARKER_SIGNED_INT32}"
                )
            if mul1_is_set and mul1_vals[i].item() != MUL1_MARKER_SIGNED_INT32:
                raise RuntimeError(
                    f"EXL3 linear shard {i}: mul1 marker is {mul1_vals[i].item()}, "
                    f"expected {MUL1_MARKER_SIGNED_INT32}"
                )

        # Build LinearEXL3 objects for EXL3 shards only (skip bf16 shards)
        linears = []
        for i in range(n_shards):
            if i in bf16_shards:
                # bf16 shards don't use LinearEXL3; store None as placeholder
                linears.append(None)
                continue
            out_tiles_start = sum(s // 16 for s in output_sizes[:i])
            out_tiles_end = out_tiles_start + output_sizes[i] // 16
            trellis_shard = layer.trellis[:, out_tiles_start:out_tiles_end, :].contiguous()
            suh_shard = layer.suh[i].contiguous()
            svh_shard = layer.svh[
                sum(output_sizes[:i]) : sum(output_sizes[: i + 1])
            ].contiguous()
            mcg_shard = layer.mcg[i].contiguous() if mcg_vals[i].item() != 0 else None
            mul1_shard = layer.mul1[i].contiguous() if mul1_vals[i].item() != 0 else None

            linear = make_linear_exl3(
                trellis_shard, suh_shard, svh_shard, mcg_shard, mul1_shard, out_dtype=torch.float16
            )
            linears.append(linear)

        layer._exl3_linears = linears
        layer._exl3_opaque_name = _exl3_register_opaque_layer(layer, "linear")
        _fused_dense_build(layer, linears)
        _fp8_proj_build(layer, linears)
        # unit test 2026-10-18: xdense 22-27 us vs exl3_mgemm 31 us for the fused q/k/v/gate, but 20-25 us vs exl3_gemm 18-19 us
        # for a single o_proj (phase/barrier fixed cost) -> multi-source layers only unless EXL3_XDENSE_SINGLE=1
        layer._exl3_xd = (_xdense_desc(linears) if (_XDENSE and not getattr(layer, "_exl3_linear_padded", False)
                                                     and not getattr(layer, "_exl3_linear_bf16_shards", [])
                                                     and (len(linears) >= 2 or os.environ.get("EXL3_XDENSE_SINGLE", "0") == "1")) else None)
        if layer._exl3_xd is not None:
            logger.info_once("EXL3 xdense descriptors ON (<= 16 rows), e.g. widths %s, slices of %d" % ([int(l.out_features) for l in linears], layer._exl3_xd["W"]))

        # Keep bf16 weights if present, remove weight staging param if all loaded
        if bf16_shards and hasattr(layer, "weight"):
            bf16_rows = sum(output_sizes[i] for i in bf16_shards)
            if bf16_rows > 0:
                layer._exl3_bf16_weight = layer.weight.data.clone()
            # Delete weight staging param only if it has rows; empty param stays as placeholder
            if layer.weight.data.shape[0] > 0:
                try:
                    delattr(layer, "weight")
                except Exception:
                    pass
        elif hasattr(layer, "weight"):
            # No bf16 shards, delete the staging param
            try:
                delattr(layer, "weight")
            except Exception:
                pass

        # Free fused parameters to avoid memory doubling
        for param_name in ("trellis", "suh", "svh", "mcg", "mul1"):
            if hasattr(layer, param_name):
                try:
                    delattr(layer, param_name)
                except Exception:
                    pass

    def apply(
        self,
        layer,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        name = getattr(layer, "_exl3_opaque_name", None)
        if name is not None and _EXL3_OPS_READY:
            y = torch.ops.vllm.exl3_linear_forward(x, name)
        else:
            y = self._apply_impl(layer, x)
        if bias is not None:
            y = y + bias
        return y

    def _apply_impl(self, layer, x: torch.Tensor) -> torch.Tensor:
        linears = getattr(layer, "_exl3_linears", None)
        if _EXL3_PREFILL_SYNC:
            _prefill_sync(int(x.numel() // x.shape[-1]))
        if not linears:
            raise RuntimeError("EXL3 linear layers were not built after weight load")

        # x shape: (batch, in_features) or (batch, ..., in_features)
        # Flatten to 2D: (rows, in_features)
        orig_shape = x.shape
        if len(orig_shape) > 2:
            # Multi-dim input: flatten to (rows, in)
            rows = 1
            for d in orig_shape[:-1]:
                rows *= d
            x_2d = x.reshape(rows, orig_shape[-1])
        else:
            x_2d = x

        # round 6: xdense takes bf16/fp16 activations directly and returns the input dtype (no cast kernels)
        xd = getattr(layer, "_exl3_xd", None)
        if xd is not None and int(x_2d.shape[0]) <= 16 and x_2d.dtype in (torch.bfloat16, torch.float16):
            y = _xdense_run(xd, x_2d.contiguous())
            if y is not None:
                return y.reshape(*orig_shape[:-1], y.shape[-1]) if len(orig_shape) > 2 else y

        f8 = getattr(layer, "_exl3_f8", None)
        if f8 is not None and int(x_2d.shape[0]) >= f8["min_rows"] and int(x_2d.shape[1]) == f8["K"]:
            y = _fp8_proj_forward(f8, x_2d, x.dtype)
            return y.reshape(*orig_shape[:-1], y.shape[-1]) if len(orig_shape) > 2 else y

        # Cast to contiguous fp16 for EXL3 shards
        x_fp16 = x_2d.to(torch.float16).contiguous()
        if getattr(layer, "_exl3_linear_padded", False):
            pad_in = int(layer._exl3_linear_input_size_per_partition) - int(x_fp16.shape[1])
            if pad_in > 0:
                x_fp16 = F.pad(x_fp16, (0, pad_in))

        fd = getattr(layer, "_exl3_fd", None)
        if fd is not None and int(x_fp16.shape[0]) <= _EXL3_FUSED_DENSE_ROWS and int(x_fp16.shape[1]) == fd["in_f"]:
            y = _fused_dense_forward(fd, x_fp16).to(dtype=x.dtype)
            return y.reshape(*orig_shape[:-1], y.shape[-1]) if len(orig_shape) > 2 else y

        # Get bf16 shards and weight if present
        bf16_shards = getattr(layer, "_exl3_linear_bf16_shards", [])
        bf16_weight = getattr(layer, "_exl3_bf16_weight", None)
        output_sizes = layer._exl3_linear_output_partition_sizes
        n_shards = len(linears)

        # Run each shard in declared order
        outputs = []
        for i in range(n_shards):
            if i in bf16_shards:
                # BF16 shard: use dense linear
                if bf16_weight is None:
                    raise RuntimeError(
                        f"EXL3 bf16 shard {i} but _exl3_bf16_weight is missing"
                    )
                bf16_idx = bf16_shards.index(i)
                out_start = sum(output_sizes[j] for j in bf16_shards[:bf16_idx])
                out_end = out_start + output_sizes[i]
                w_shard = bf16_weight[out_start:out_end]
                out = F.linear(x_2d, w_shard).to(dtype=torch.float32)
                outputs.append(out)
            else:
                # EXL3 shard
                linear = linears[i]
                if linear is None:
                    raise RuntimeError(f"EXL3 linear shard {i} is None")
                out = _dense_forward(linear, x_fp16)
                outputs.append(out)

        # Concatenate shards along output dimension
        if len(outputs) > 1:
            y = torch.cat(outputs, dim=1)
        else:
            y = outputs[0]

        # Trim padded output columns (svh = 0 there, so they are zeros)
        if getattr(layer, "_exl3_linear_padded", False):
            y = y[:, : sum(layer._exl3_linear_true_out)]

        # Cast back to input dtype
        y = y.to(dtype=x.dtype)

        # Restore original shape
        if len(orig_shape) > 2:
            y = y.reshape(*orig_shape[:-1], y.shape[-1])

        return y

if _CPU_PF_TOP_SMALL > 0:
    logger.info("EXL3 CPU prefill: n25 small-call hybrid ON (%d busiest CPU experts -> PCIe group kernel at %d..%d tokens)" % (_CPU_PF_TOP_SMALL, _CPU_PF_TOP_SMALL_MIN, _CPU_PF_TOP_SMALL_MAX))

# n92 (2026-11-10): apply_exl3_batched_fat copies gate/up trellis into packed13 and the svh into svh13 for every fat expert, but
# only the shared-suh branch (exl3_fat_gemm / w13 reconstruct) reads them; the distinct-suh branch reconstructs w_gate / w_up from
# gate.trellis / up.trellis directly. Skipping the dead stores is exact. EXL3_FAT_SKIP_DEAD=0 restores them.
_N92_SKIP_DEAD = [os.environ.get("EXL3_FAT_SKIP_DEAD", "1") == "1"]
print(f"[n92] fat-path dead packed13/svh13 copies {'skipped (distinct-suh experts)' if _N92_SKIP_DEAD[0] else 'kept'}", flush=True)


# ---- n108 (S4 per-layer MoE glue, 2026-11-11). Line-preserving edits at 1243-1244, 1299 (NOSUBMIT twin only), 1499-1500, 1536,
# 2545, 2775; helpers below. EXL3_N108 bits (all exact, eager steps of > 64 rows only, never under graph capture):
#   1  ZL  zero fill of the fp32 MoE output + fp16 copy of the activations issued after the routing sync (counts.tolist) instead of
#          before it, so they run inside the host planning gap rather than ahead of the sync
#   2  CA  routed output handed back in fp32; the runner's shared + routed add rounds it to bf16 and adds in one pass (n108 kernel)
#   8  SL  shared expert issued after the routing sync (main stream) instead of before routing          (hook: moe_runner_n108.py)
#   16 SA  shared expert issued after the routing sync on vLLM's aux stream, joined at the add          (hook: moe_runner_n108.py)
# Measurement-only (NOSUBMIT, set by the n108 instrument): 4 check, 32 twin zeros+half, 64 twin cast+add, 128 twin shared expert,
#   256 skip zeros+half (stale buffers: wrong values), 512 skip cast+add (routed dropped: wrong values), 1024 SX (vLLM aux-stream
#   shared expert above 256 rows), 2048 twin fat reconstructs.
_N108 = [int(os.environ.get("EXL3_N108", "0"))]
_N108_CA_ARMED = [False]
_N108_PEND = []          # deferred shared expert: [(SharedExperts, input, output idx, on_aux)]
_N108_CHK = [None]       # instrument: callable(site, **fields)
_N108_STALE = {}
_N108_REF = []           # check mode: the stock-site reference of a deferred value
_N108_SAID = set()


def _n108_say(key, msg):
    if key not in _N108_SAID:
        _N108_SAID.add(key)
        print(f"[n108] {msg}", flush=True)


def _n108_live(rows):
    return rows > 64 and not torch.cuda.is_current_stream_capturing()


def _n108_stock(x2d):
    """line 1499: returns (out, xh), (out, None) for the stock xh line, or (None, None) when ZL defers both."""
    tokens, hidden = x2d.shape
    m = _N108[0]
    if _N108_STALE and not m & 256:
        _N108_STALE.clear()                        # NOSUBMIT buffers only live while a skip mode is latched
    if not _n108_live(tokens) or not (m & (1 | 32 | 256)):
        return torch.zeros(tokens, hidden, dtype=torch.float32, device=x2d.device), None
    if m & 256:                                    # NOSUBMIT: no zero fill, no cast (stale buffers)
        k = (tokens, hidden, x2d.device)
        if k not in _N108_STALE:
            _N108_STALE[k] = (torch.zeros(tokens, hidden, dtype=torch.float32, device=x2d.device), x2d.contiguous().half())
        return _N108_STALE[k]
    if m & 1 and _EXL3_NO_FAT_SLICE and 0 < FAT_EXPERT_THRESHOLD < TEMP_ROWS_FUSED:   # the slicing path (needs out) is off
        if m & 4:
            _N108_REF[:] = [x2d.contiguous().half()]      # reference taken at the stock site
        _n108_say("zl", f"ZL active: zeros + fp16 copy after the routing sync (first call {tokens} rows)")
        return None, None
    out = torch.zeros(tokens, hidden, dtype=torch.float32, device=x2d.device)
    if m & 32:                                     # NOSUBMIT twin: the same two passes once more, results dropped
        torch.zeros(tokens, hidden, dtype=torch.float32, device=x2d.device); x2d.contiguous().half()
    return out, None


def _n108_mk(x2d):
    tokens, hidden = x2d.shape
    out = torch.zeros(tokens, hidden, dtype=torch.float32, device=x2d.device)
    xh = x2d.contiguous().half()
    if _N108[0] & 4 and _N108_CHK[0] is not None:
        ref = _N108_REF.pop() if _N108_REF else x2d.contiguous().half()
        _N108_CHK[0]("zl", rows=tokens, equal=bool(torch.equal(xh, ref) and int(out.count_nonzero()) == 0))
    return out, xh


def _n108_after_sync():
    se, inp, idx, aux = _N108_PEND.pop()
    st = getattr(se, "_stream", None) if aux else None
    if st is not None:
        try:
            ev = torch.cuda.Event()
            ev.record()
            with torch.cuda.stream(st):
                st.wait_event(ev)
                se._output[idx] = se._layer(inp)
                done = torch.cuda.Event()
                done.record(st)
            se._n108_done = done
            _n108_say("sa", f"SA active: shared expert on the aux stream after the routing sync ({inp.shape[0]} rows)")
            return
        except Exception as e:                       # fail closed: the main stream
            _n108_say("sa-fail", f"SA failed, main stream instead: {e!r}")
            se._output[idx] = None
    se._output[idx] = se._layer(inp)
    _n108_say("sl", f"SL active: shared expert after the routing sync ({inp.shape[0]} rows)")


def n108_shared(se, inp, order):
    """moe_runner_n108.py line 596: SL / SA defer the shared expert to just after the routing sync (_n108_after_sync)."""
    m = _N108[0]
    computes = order == type(order).NO_OVERLAP and se._determine_shared_experts_order(inp) == order
    if computes and m & (8 | 16) and _n108_live(inp.shape[0]) and se._output[se._output_idx] is None:
        _N108_PEND.append((se, inp, se._output_idx, bool(m & 16)))
        if m & 4:
            se._n108_inp = inp
            se._n108_ref = se._layer(inp)                # reference taken at the stock site
        return None
    r = se(inp, order)
    if computes and m & (4 | 128) and _n108_live(inp.shape[0]):
        if m & 128:                                  # NOSUBMIT twin, result dropped
            se._layer(inp)
        if m & 4:
            se._n108_inp = inp
    return r


def n108_shared_out(se):
    """moe_runner_n108.py line 649: a deferral that never reached the routing sync runs here; SA joins its aux stream."""
    if _N108_PEND and _N108_PEND[-1][0] is se:
        _n108_after_sync()
    done = se.__dict__.pop("_n108_done", None)
    if done is not None:
        torch.cuda.current_stream().wait_event(done)
    inp = se.__dict__.pop("_n108_inp", None)
    ref = se.__dict__.pop("_n108_ref", None)
    y = se.output
    if inp is not None and _N108[0] & 4 and _N108_CHK[0] is not None and y is not None:
        ref = se._layer(inp) if ref is None else ref
        _N108_CHK[0]("shared", rows=int(inp.shape[0]), equal=bool(torch.equal(y, ref)), how=int(_N108[0] & (8 | 16 | 1024)))
    return y


def _n108_keep32(out, x):
    a = _N108_CA_ARMED[0]
    _N108_CA_ARMED[0] = False
    return a and out.dtype == torch.float32 and x.dtype == torch.bfloat16 and out.is_contiguous()


def _n108_cast(out, x):
    r = out.to(dtype=x.dtype)
    if _N108[0] & 64 and _n108_live(out.shape[0]):   # NOSUBMIT twin
        out.to(dtype=x.dtype)
    return r


_N108_K = [None]


def _n108_kernel():
    if _N108_K[0] is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _n108_ca(s_ptr, f_ptr, o_ptr, N, BLOCK: tl.constexpr):
            offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            m = offs < N
            # explicit round-to-nearest-even to bf16 (as c10::BFloat16), so the result does not depend on Triton's cast mode
            s = tl.load(s_ptr + offs, mask=m, other=0.0).to(tl.float32)
            f = tl.load(f_ptr + offs, mask=m, other=0.0)
            b = f.to(tl.int32, bitcast=True)
            fr = ((b + (((b >> 16) & 1) + 0x7FFF)) & -65536).to(tl.float32, bitcast=True)
            fr = tl.where(f != f, f, fr)                     # the stock out.to(bf16), as fp32
            t = s + fr                                       # bf16 + bf16 computed in fp32 (aten opmath)
            c = t.to(tl.int32, bitcast=True)
            tr = ((c + (((c >> 16) & 1) + 0x7FFF)) & -65536).to(tl.float32, bitcast=True)
            tr = tl.where(t != t, t, tr)
            tl.store(o_ptr + offs, tr.to(tl.bfloat16), mask=m)   # exact: the low 16 bits are already zero

        _N108_K[0] = (_n108_ca, triton.cdiv)
    return _N108_K[0]


def _n108_ca(s, f):
    """bf16(shared + bf16(routed_fp32)) in one pass: the stock out.to(bf16) then shared + routed, bit for bit."""
    k, cdiv = _n108_kernel()
    o = torch.empty_like(s)
    n = s.numel()
    k[(cdiv(n, 4096),)](s, f, o, n, BLOCK=4096, num_warps=8)
    return o


def n108_arm(runner, hidden_states):
    """moe_runner_n108.py line 737: may this call's routed output come back in fp32 (CA)?"""
    ok = False
    if _N108[0] & 2:
        try:
            ok = bool(_n108_live(hidden_states.shape[0]) and hidden_states.dtype == torch.bfloat16
                      and runner._shared_experts is not None and getattr(runner, "routed_scaling_factor", None) == 1.0
                      and getattr(runner, "routed_output_transform", 0) is None and not runner._fused_output_is_reduced)
        except Exception:
            ok = False                             # fail closed: the stock bf16 return
    _N108_CA_ARMED[0] = ok


def n108_add(s, f):
    """moe_runner_n108.py line 789 (shared + routed)."""
    _N108_CA_ARMED[0] = False
    m = _N108[0]
    if f.dtype == torch.float32 and s.dtype == torch.bfloat16:
        if s.shape == f.shape and s.is_contiguous() and f.is_contiguous():
            try:
                r = _n108_ca(s, f)
            except Exception as e:                   # fail closed: the stock cast + add
                _n108_say("ca-fail", f"CA kernel failed, stock cast + add: {e!r}")
                return s + f.to(s.dtype)
            _n108_say("ca", f"CA active: fp32 routed output, one-pass cast + add ({tuple(s.shape)})")
            if m & 4 and _N108_CHK[0] is not None:
                _N108_CHK[0]("ca", rows=int(s.shape[0]), equal=bool(torch.equal(r, s + f.to(torch.bfloat16))))
            return r
        f = f.to(s.dtype)
    if m & 512 and _n108_live(s.shape[0]):          # NOSUBMIT: routed contribution dropped
        return s
    r = s + f
    if m & 64 and _n108_live(s.shape[0]):           # NOSUBMIT twin
        s + f
    return r


def n108_one(f):
    """moe_runner_n108.py line 791 (no shared expert)."""
    _N108_CA_ARMED[0] = False
    return f.to(torch.bfloat16) if f.dtype == torch.float32 else f
