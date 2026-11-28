# install the apport exception handler if available
try:
    import apport_python_hook
except ImportError:
    pass
else:
    apport_python_hook.install()

import sys

if "/opt/dsv41-patch" not in sys.path:
    sys.path.insert(0, "/opt/dsv41-patch")

# Load vLLM general plugins in every process (API, EngineCore, workers).
# VLLM_PLUGINS=vllm_exl3 is not enough on this image: EngineCore can resolve
# --quantization exl3 before load_general_plugins() runs.
try:
    from vllm.plugins import load_general_plugins

    load_general_plugins()
except Exception:
    pass

# DSV4.1 mapper picks weight_scale vs weight_scale_inv from
# quant_config.weight_block_size == [32, 32]. Exl3Config keeps that field
# inside non_routed_quantization, so copy it onto the config object.
try:
    from vllm_exl3.exl3 import Exl3Config

    _exl3_from_config = Exl3Config.from_config.__func__

    @classmethod
    def _exl3_from_config_with_block_size(cls, config):
        inst = _exl3_from_config(cls, config)
        nr = getattr(inst, "non_routed_quantization", None) or {}
        wbs = nr.get("weight_block_size") or config.get("weight_block_size")
        if wbs is not None:
            try:
                inst.weight_block_size = list(wbs)
            except AttributeError:
                pass  # vllm-exl3 >= 8f4517e8 exposes weight_block_size as a read-only property
        return inst

    Exl3Config.from_config = _exl3_from_config_with_block_size
except Exception:
    pass

# DSv4 sparse-MLA mixed warmup still dummy-forwards through DeepGEMM paged-MQA
# (block_kv must be 32 or 64) after autotune is disabled. Skip that warmup.
try:
    import vllm.model_executor.warmup.kernel_warmup as _kw

    _kw.deepseek_v4_sparse_mla_attention_warmup = lambda worker: None
    _kw.kernel_warmup = lambda worker: None
except Exception:
    pass

try:
    from vllm.v1.worker.gpu_worker import Worker
    from vllm.v1.worker.worker_base import CompilationTimes

    import os as _os
    # the GB10 recipe no-op'd this to dodge a DeepGEMM warmup assert, but it also skips CUDA graph
    # capture (decode ran eager at ~31 tok/s). With the MXFP4 indexer that assert no longer fires.
    if _os.environ.get("DSV41_SKIP_WARMUP", "0") == "1":
        Worker.compile_or_warm_up_model = lambda self: CompilationTimes(0.0, 0.0)
except Exception:
    pass

# FlashInfer SM120 DSV4 decode is compiled only for page_block_size=64.
# Upstream V4.1 hardcodes SWA pages to 32 (DeepGEMM paged-MQA).
try:
    if __import__("os").environ.get("DS41_SM120_PAGE", "1") == "0":   # off on vLLM main (upstream SM12 pages = 128)
        raise ImportError("DS41_SM120_PAGE=0")
    from sm120_page import coerce_swa_block_size
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache

    _swa_init = DeepseekV4SWACache.__init__

    def _swa_init_sm120_page(self, *args, **kwargs):
        if "block_size" in kwargs:
            kwargs["block_size"] = coerce_swa_block_size(kwargs["block_size"])
        elif len(args) >= 7:
            args = list(args)
            args[6] = coerce_swa_block_size(args[6])
            args = tuple(args)
        return _swa_init(self, *args, **kwargs)

    DeepseekV4SWACache.__init__ = _swa_init_sm120_page
except Exception:
    pass

# Indexer + compressed MLA share a packed KV group, so they must agree.
# DeepGEMM paged-MQA asserts block_kv in {32, 64}; FlashInfer DSV4 decode
# wants page 64. Upstream reports 128 on SM12, which then has no common size
# if only the indexer is pinned to 64.
try:
    if __import__("os").environ.get("DS41_SM120_PAGE", "1") == "0":   # off on vLLM main (upstream SM12 pages = 128)
        raise ImportError("DS41_SM120_PAGE=0")
    from sm120_page import indexer_kernel_block_sizes
    try:   # vLLM <= 2026-09-10 tree (deepseekv41-flash-0909 image)
        from vllm.models.deepseek_v4_1.nvidia.flashinfer_sparse import (
            DeepseekV4FlashInferMLASparseBackend,
        )
    except ImportError:   # later main renamed the package to deepseek_v41
        from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
            DeepseekV4FlashInferMLASparseBackend,
        )
    from vllm.v1.attention.backends.mla.indexer import DeepseekV4IndexerBackend

    _kbs = staticmethod(lambda *a, **k: list(indexer_kernel_block_sizes()))
    DeepseekV4IndexerBackend.get_supported_kernel_block_sizes = _kbs
    DeepseekV4FlashInferMLASparseBackend.get_supported_kernel_block_sizes = _kbs
    try:   # later main: V4.1 indexer subclass overrides the method (128 on SM12)
        from vllm.v1.attention.backends.mla.indexer import DeepseekV41IndexerBackend
        # vLLM #57028 geometry: ratio-2 compressed layers page at 128 tokens (= 64 states), ratio-1 at 64. Offer both so
        # each group's manager page is taken as-is (the BLHNC/BLNHC layouts cannot split a 128 page into 2 x 64).
        _kbs = staticmethod(lambda *a, **k: sorted(set(indexer_kernel_block_sizes()) | {128}))
        DeepseekV4IndexerBackend.get_supported_kernel_block_sizes = _kbs
        DeepseekV4FlashInferMLASparseBackend.get_supported_kernel_block_sizes = _kbs
        DeepseekV41IndexerBackend.get_supported_kernel_block_sizes = _kbs
    except ImportError:
        pass
except Exception:
    pass

# --language-model-only still flattens vision_max_n_token onto hf_config, so
# SWA prefill index rows widen to window+1024=1152. SM120 DSV4 decode topk is
# {128,192,256,512,1024}. Do not zero vision_n_layers: VL checkpoints ship
# gate.bias_vl and load_weights KeyErrors without that param.
try:
    if __import__("os").environ.get("DS41_TEXT_ONLY_ROWS", __import__("os").environ.get("DS41_SM120_PAGE", "1")) == "0":
        raise ImportError("DS41_TEXT_ONLY_ROWS=0")   # vLLM main widens SWA rows only when an image is present
    from sm120_page import text_only_max_image_tokens
    from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

    _v41_cfg_init = DeepseekV41Config.__init__

    def _v41_cfg_init_text_only(self, *args, **kwargs):
        _v41_cfg_init(self, *args, **kwargs)
        # (2026-10-02) keep the real image-token budget for the image preprocessor (patched below); attention keeps 0
        self.ds41_image_tokens = int(getattr(self, "vision_max_n_token", 0) or 0)
        self.vision_max_n_token = text_only_max_image_tokens(
            getattr(self, "vision_max_n_token", 0), True
        )

    DeepseekV41Config.__init__ = _v41_cfg_init_text_only
except Exception:
    pass

# (2026-10-02) image input with the text-only hook above kept ON, so attention sees vision_max_n_token = 0 exactly as in the
# validated text-only configuration (vLLM's shared DeepSeek-V4 sparse-attention helpers size prefill index widths from it; V4.1
# image tokens use the plain causal window). Only the image preprocessor (per-image token budget for resizing, the dummy profiling
# image, max tokens per image) reads the stashed real budget -- with 0 it divided by zero at startup. DS41_VISION_BUDGET=0 = off.
try:
    if __import__("os").environ.get("DS41_VISION_BUDGET", "1") == "0":
        raise ImportError("DS41_VISION_BUDGET=0")
    import vllm.models.deepseek_v41.common.mm_preprocess as _mmp

    def _ds41_img_budget(cfg):
        return int(getattr(cfg, "ds41_image_tokens", 0) or getattr(cfg, "vision_max_n_token", 0) or 0)

    _imgproc_init = _mmp.DeepseekV4VLImageProcessor.__init__

    def _imgproc_init_ds41(self, config, *a, **k):
        _imgproc_init(self, config, *a, **k)
        self.max_n_token = _ds41_img_budget(config)

    _mmp.DeepseekV4VLImageProcessor.__init__ = _imgproc_init_ds41

    def _max_tokens_ds41(self, seq_len, mm_counts):
        return {"image": _ds41_img_budget(self.get_hf_config())}

    _mmp.DeepseekV4VLProcessingInfo.get_mm_max_tokens_per_item = _max_tokens_ds41

    def _most_features_ds41(self):
        cfg = self.get_hf_config(); budget = _ds41_img_budget(cfg)
        side = budget * cfg.vision_patch_size * cfg.vision_downsample_ratio
        h, w = _mmp.solve_resize_ratio(side, side, cfg.vision_patch_size, cfg.vision_downsample_ratio, budget)
        return _mmp.ImageSize(width=w, height=h)

    _mmp.DeepseekV4VLProcessingInfo.get_image_size_with_most_features = _most_features_ds41
except Exception as _e_vb:
    if "DS41_VISION_BUDGET=0" not in str(_e_vb):
        print(f"[sitecustomize] DS41_VISION_BUDGET hook failed: {_e_vb!r}", file=__import__("sys").stderr)

# allow the MXFP4 sparse-indexer K cache on SM120. vLLM gates it to sm_10x, but DeepGEMM's
# paged MQA logits accept FP4 at block_kv 32/64 on arch 12, and V4.1's ratio-2 compressed layers
# page at block_size/2 = 32 tokens, which the FP8 indexer path rejects on SM120 (needs 64).
try:
    if __import__("os").environ.get("DS41_FP4_INDEXER", "1") == "0":   # off on vLLM main (upstream SM12 pages = 128)
        raise ImportError("DS41_FP4_INDEXER=0")
    import vllm.v1.attention.backends.mla.indexer as _dsa_idx

    def _dsa_indexer_uses_fp4_sm120(vllm_config):
        kv = vllm_config.attention_config.resolve_indexer_kv_dtype("fp8")
        if kv not in _dsa_idx.DSA_INDEXER_KV_DTYPES:
            raise ValueError(f"indexer_kv_dtype={kv!r} is not supported by the DeepSeek sparse indexer")
        return kv == "mxfp4"

    _dsa_idx.dsa_indexer_uses_fp4 = _dsa_indexer_uses_fp4_sm120
    for _m in ("vllm.models.deepseek_v4_1.attention", "vllm.models.deepseek_v41.attention", "vllm.models.deepseek_v4.attention"):
        try:
            __import__(_m, fromlist=["_"]).dsa_indexer_uses_fp4 = _dsa_indexer_uses_fp4_sm120
        except Exception:
            pass
except Exception:
    pass

# optional custom exl3_moe kernel (kernels/build/<XMOE_EXT>), e.g. XMOE_EXT=xmoe_mt4 (multi-M prefill reuse).
# The plugin resolves exllamav3_ext.exl3_moe at call time, so rebinding the module attribute is enough.
try:
    import os as _os3
    _xm = _os3.environ.get("XMOE_EXT")
    if _xm:
        import sys as _sys3, importlib as _il3, torch as _torch3  # torch first: the extension links libtorch
        _p = f"/opt/recipe/kernels/build/{_xm}"
        if _p not in _sys3.path:
            _sys3.path.insert(0, _p)
        _xmod = _il3.import_module(_xm)
        import exllamav3_ext as _ev3
        _ev3.exl3_moe = _xmod.exl3_moe
        _ev3.exl3_moe_max_concurrency = _xmod.exl3_moe_max_concurrency
        for _xn in ("xmoe_set_force_group", "xmoe_set_lock_slot", "xmoe_set_sm_budget", "xmoe_set_group_width"):  # host-expert split (3c+) / overlap (3d+)
            if hasattr(_xmod, _xn):
                setattr(_ev3, _xn, getattr(_xmod, _xn))
except Exception as _e3:
    import sys as _sys4
    print(f"[sitecustomize] XMOE_EXT hook failed: {_e3!r}", file=_sys4.stderr)

# hybrid dense MXFP8 (DENSE_HYBRID_M=<rows>, needs --linear-backend marlin). Marlin (W8A16) wins at decode row
# counts, FlashInfer CUTLASS (W8A8, FP8 tensor cores) at prefill row counts (dense was 9% of prefill on FlashInfer vs
# 20% on Marlin). Keep both layouts and route per call by rows. Compilation mode is NONE here, so the branch runs at
# call time: decode CUDA graphs (<=48 rows) capture Marlin, eager prefill takes FlashInfer. Costs one extra FP8 copy
# of the dense weights (~3.3 GiB/rank on V4.1): lower KV_MEM to compensate.
try:
    import os as _os5
    _hm = int(_os5.environ.get("DENSE_HYBRID_M", "0") or 0)
    if _hm > 0:
        import torch as _t5
        from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel as _MK5
        _mk5_pwal = _MK5.process_weights_after_loading
        _mk5_apply = _MK5.apply_weights
        _hyb5_n = [0, 0]

        def _hyb5_pwal(self, layer):
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import MXFP8_BLOCK_SIZE, swizzle_mxfp8_scale
            w = layer.weight.data
            fi = None
            if w.dim() == 2 and w.dtype == _t5.float8_e4m3fn:
                N, K = w.shape
                if K % MXFP8_BLOCK_SIZE == 0 and K >= 128 and N >= 128:
                    s2d = layer.weight_scale.data[:N, :K // MXFP8_BLOCK_SIZE].contiguous()
                    b = getattr(layer, "bias", None)
                    fi = (w.contiguous(), swizzle_mxfp8_scale(s2d, M=N, K=K).contiguous(), N, K,
                          None if b is None else b.data.clone())
            _mk5_pwal(self, layer)  # rebinds layer.weight/weight_scale/bias to Marlin layouts; fi keeps the originals
            layer._hyb5_fi = fi
            _hyb5_n[0 if fi is not None else 1] += 1
            if sum(_hyb5_n) in (1, 50, 100, 200, 400):
                print(f"[sitecustomize] DENSE_HYBRID_M={_hm}: {_hyb5_n[0]} layers hybrid, {_hyb5_n[1]} Marlin-only", file=sys.stderr)

        def _hyb5_apply(self, layer, x, bias=None):
            fi = getattr(layer, "_hyb5_fi", None)
            if fi is not None and x.numel() // x.shape[-1] > _hm:
                from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
                from vllm.utils import flashinfer as _vfi5
                w, s, N, K, b0 = fi
                xs = x.shape
                xq, xsc = mxfp8_e4m3_quantize(x.reshape(-1, K).contiguous(), is_sf_swizzled_layout=True)
                out = _vfi5.mm_mxfp8(xq, w.t(), xsc, s, out_dtype=x.dtype, backend="cutlass")
                if bias is not None:
                    out = out + (b0 if b0 is not None else bias)
                return out.view(*xs[:-1], N)
            return _mk5_apply(self, layer, x, bias)

        _MK5.process_weights_after_loading = _hyb5_pwal
        _MK5.apply_weights = _hyb5_apply
except Exception as _e5:
    print(f"[sitecustomize] DENSE_HYBRID hook failed: {_e5!r}", file=sys.stderr)

# (2026-09-28) SM120 decode GEMM fixes found by the torch profile (both opt-in).
# DS41_ROUTER_SPLITK=1: MoE router logits (GateLinear, bf16 x bf16 -> fp32) for <= 64 rows via a deterministic Triton
#   split-K kernel. vLLM's split-K router kernels are gated to SM90/SM100; on SM120 cuBLAS picks a 32x32-tile kernel
#   that runs 12 CTAs on 188 SMs (~7% of memory bandwidth, 1.25 ms per decode step on V4.1).
# DS41_MHC_SPLITS=<n>: let the mHC prenorm GEMM use <n> K-splits at decode sizes (vLLM bounds it to 16 -> 16 CTAs).
try:
    import os as _os7
    if _os7.environ.get("DS41_ROUTER_SPLITK", "0") == "1":
        import torch as _t7, triton as _tr7, triton.language as _tl7
        from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear as _GL7

        @_tr7.jit
        def _ds41_router_partial(x_ptr, w_ptr, p_ptr, M, N, K, KS,
                                 BM: _tl7.constexpr, BN: _tl7.constexpr, BK: _tl7.constexpr):
            pid_n = _tl7.program_id(0); pid_s = _tl7.program_id(1)
            rm = _tl7.arange(0, BM); rn = pid_n * BN + _tl7.arange(0, BN); rk = _tl7.arange(0, BK)
            acc = _tl7.zeros((BM, BN), dtype=_tl7.float32)
            k0 = pid_s * KS
            for kk in range(0, KS, BK):
                k = k0 + kk + rk
                xa = _tl7.load(x_ptr + rm[:, None] * K + k[None, :], mask=(rm[:, None] < M) & (k[None, :] < K), other=0.0)
                wa = _tl7.load(w_ptr + rn[:, None] * K + k[None, :], mask=(rn[:, None] < N) & (k[None, :] < K), other=0.0)
                acc += _tl7.dot(xa, _tl7.trans(wa))
            _tl7.store(p_ptr + pid_s * M * N + rm[:, None] * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))

        # 2026-10-18 (DS4.1-1017 round, DS41_ROUTER_FUSED=1): the same partials + an acq_rel ticket per output tile; the last
        # program of each tile sums the S partials in split order (= _ds41_router_reduce's order: bit-identical) -> one launch.
        @_tr7.jit
        def _ds41_router_fused(x_ptr, w_ptr, p_ptr, o_ptr, c_ptr, M, N, K, KS,
                               BM: _tl7.constexpr, BN: _tl7.constexpr, BK: _tl7.constexpr):
            pid_n = _tl7.program_id(0); pid_s = _tl7.program_id(1); S = _tl7.num_programs(1)
            rm = _tl7.arange(0, BM); rn = pid_n * BN + _tl7.arange(0, BN); rk = _tl7.arange(0, BK)
            acc = _tl7.zeros((BM, BN), dtype=_tl7.float32)
            k0 = pid_s * KS
            for kk in range(0, KS, BK):
                k = k0 + kk + rk
                xa = _tl7.load(x_ptr + rm[:, None] * K + k[None, :], mask=(rm[:, None] < M) & (k[None, :] < K), other=0.0)
                wa = _tl7.load(w_ptr + rn[:, None] * K + k[None, :], mask=(rn[:, None] < N) & (k[None, :] < K), other=0.0)
                acc += _tl7.dot(xa, _tl7.trans(wa))
            msk = (rm[:, None] < M) & (rn[None, :] < N)
            _tl7.store(p_ptr + pid_s * M * N + rm[:, None] * N + rn[None, :], acc, mask=msk)
            _tl7.debug_barrier()
            ticket = _tl7.atomic_add(c_ptr + pid_n, 1, sem="acq_rel")
            if ticket == S - 1:
                _tl7.debug_barrier()
                r = _tl7.zeros((BM, BN), dtype=_tl7.float32)
                for s in range(0, S):
                    r += _tl7.load(p_ptr + s * M * N + rm[:, None] * N + rn[None, :], mask=msk, other=0.0, cache_modifier=".cg")
                _tl7.store(o_ptr + rm[:, None] * N + rn[None, :], r, mask=msk)
                _tl7.store(c_ptr + pid_n, 0)

        _ds41_rfused = _os7.environ.get("DS41_ROUTER_FUSED", "0") == "1"
        # unit test 2026-10-19: neutral at <= 6 rows, slower from 12 rows (24: 8.5 -> 20.4 us) -> rows <= DS41_ROUTER_FUSED_MAX_M only
        _ds41_rfmax = int(_os7.environ.get("DS41_ROUTER_FUSED_MAX_M", "8"))
        _ds41_rcnt = {}; _ds41_rslot = [0]

        def _ds41_router_tickets(dev, nb):
            buf = _ds41_rcnt.get(dev.index)
            if buf is None:
                if _t7.cuda.is_current_stream_capturing():
                    return None
                buf = _ds41_rcnt[dev.index] = _t7.zeros(64 * 256, dtype=_t7.int32, device=dev)
            k = _ds41_rslot[0]; _ds41_rslot[0] = (k + 1) % 64
            return buf[k * 256:k * 256 + nb] if nb <= 256 else None

        @_tr7.jit
        def _ds41_router_reduce(p_ptr, o_ptr, S, MN, BLOCK: _tl7.constexpr):
            i = _tl7.program_id(0) * BLOCK + _tl7.arange(0, BLOCK); m = i < MN
            acc = _tl7.zeros((BLOCK,), dtype=_tl7.float32)
            for s in range(0, S):
                acc += _tl7.load(p_ptr + s * MN + i, mask=m, other=0.0)
            _tl7.store(o_ptr + i, acc, mask=m)
        triton_cdiv7 = lambda a, b: (a + b - 1) // b

        _ds41_nsm = [0]
        def _ds41_router_gemm(x, w):
            M, K = x.shape; N = w.shape[0]; BN, BK = 64, 64
            BM = 16 if M <= 16 else 32 if M <= 32 else 64
            if not _ds41_nsm[0]:
                _ds41_nsm[0] = _t7.cuda.get_device_properties(x.device).multi_processor_count
            nkb = (K + BK - 1) // BK; nb = (N + BN - 1) // BN
            S = max(1, min(nkb, (2 * _ds41_nsm[0]) // nb))
            while nkb % S:
                S -= 1
            part = _t7.empty((S, M, N), dtype=_t7.float32, device=x.device)
            cnt = _ds41_router_tickets(x.device, nb) if (_ds41_rfused and S > 1 and M <= _ds41_rfmax) else None
            if cnt is not None:
                out = _t7.empty((M, N), dtype=_t7.float32, device=x.device)
                _ds41_router_fused[(nb, S)](x, w, part, out, cnt, M, N, K, (nkb // S) * BK, BM=BM, BN=BN, BK=BK)
                return out
            _ds41_router_partial[(nb, S)](x, w, part, M, N, K, (nkb // S) * BK, BM=BM, BN=BN, BK=BK)
            if S == 1:
                return part[0]
            if _os7.environ.get("DS41_ROUTER_TORCH_SUM", "0") == "1":
                return part.sum(0)
            # 2026-09-30: torch's dim-0 reduce launched a generic reduce kernel at ~18 us/call (3.5x the split-K GEMM, 43 calls
            # per decode step); a flat Triton sum over the S partials is deterministic and ~3 us.
            out = _t7.empty((M, N), dtype=_t7.float32, device=x.device)
            _ds41_router_reduce[(triton_cdiv7(M * N, 1024),)](part, out, S, M * N, BLOCK=1024)
            return out

        _gl7_fwd = _GL7.forward
        _gl7_seen = set()
        def _ds41_gl_forward(self, x):
            # in-situ V4.1 router: out_dtype None -> vLLM's tier-5 F.linear bf16 (cutlass 32x32 wmma, 12 CTAs, ~29 us); fp32 -> tier 4
            ok = (x.dim() == 2 and 0 < x.shape[0] <= 64 and x.dtype == _t7.bfloat16 and self.weight.dtype == _t7.bfloat16
                  and self.out_dtype in (None, _t7.float32, _t7.bfloat16) and getattr(self, "bias", None) is None
                  and self.weight.is_contiguous())
            key = (ok, x.dim(), min(x.shape[0], 65), x.dtype, self.weight.dtype, self.out_dtype, getattr(self, "bias", None) is None)
            if key not in _gl7_seen and len(_gl7_seen) < 16:   # one line per call signature (which condition fails on a new tree)
                _gl7_seen.add(key)
                print(f"[sitecustomize] DS41_ROUTER_SPLITK call: split-K={ok} x{tuple(x.shape)} {x.dtype} w{tuple(self.weight.shape)} "
                      f"{self.weight.dtype} contig={self.weight.is_contiguous()} out={self.out_dtype} bias_none={key[-1]}", file=sys.stderr)
            if ok:
                y = _ds41_router_gemm(x if x.is_contiguous() else x.contiguous(), self.weight)
                return (y if self.out_dtype == _t7.float32 else y.to(_t7.bfloat16)), None
            return _gl7_fwd(self, x)
        _GL7.forward = _ds41_gl_forward
        _GL7._ds41_router_gemm = staticmethod(_ds41_router_gemm)
        # 2026-10-18 (DS4.1-1017 round, DS41_WPROJ_SPLITK=1): the sparse-attention indexer's weights_proj (bf16 ReplicatedLinear
        # 5120 -> 32 heads, 328 KB) runs at decode sizes as a 2-CTA cutlass wmma kernel (~30 us, ~11 GB/s; 8 per verify step). Route it
        # through the same split-K kernel as the router (fp32 accumulation, then bf16 like F.linear).
        if _os7.environ.get("DS41_WPROJ_SPLITK", "0") == "1":
            from vllm.model_executor.layers import linear as _lin7
            _rl7_init = _lin7.ReplicatedLinear.__init__

            def _ds41_rl_init(self, *a, **k):
                _rl7_init(self, *a, **k)
                self._ds41_wp = str(k.get("prefix", "")).endswith(".weights_proj")
            _lin7.ReplicatedLinear.__init__ = _ds41_rl_init
            _ulm7_apply = _lin7.UnquantizedLinearMethod.apply
            _wp7_lo, _wp7_hi = 2, int(_os7.environ.get("DS41_WPROJ_MAX_M", "16"))

            def _ds41_ulm_apply(self, layer, x, bias=None, *a, **k):
                # unit test 2026-10-19: cuBLAS is slow only at 6..12 rows (~20 us, 2 CTAs); at 1 and >= 24 rows it beats split-K
                if (getattr(layer, "_ds41_wp", False) and bias is None and not a and not k and x.dim() == 2
                        and _wp7_lo <= x.shape[0] <= _wp7_hi
                        and x.dtype == _t7.bfloat16 and layer.weight.dtype == _t7.bfloat16 and layer.weight.is_contiguous()):
                    return _ds41_router_gemm(x if x.is_contiguous() else x.contiguous(), layer.weight).to(x.dtype)
                return _ulm7_apply(self, layer, x, bias, *a, **k)
            _lin7.UnquantizedLinearMethod.apply = _ds41_ulm_apply
            print("[sitecustomize] DS41_WPROJ_SPLITK: indexer weights_proj <=64 rows -> Triton split-K", file=sys.stderr)
        print("[sitecustomize] DS41_ROUTER_SPLITK: GateLinear <=64 rows -> Triton split-K" + (" (fused reduce)" if _ds41_rfused else ""),
              file=sys.stderr)
except Exception as _e7:
    print(f"[sitecustomize] DS41_ROUTER_SPLITK hook failed: {_e7!r}", file=sys.stderr)
try:
    import os as _os8
    _ms8 = int(_os8.environ.get("DS41_MHC_SPLITS", "0") or 0)
    if _ms8 > 16:
        import vllm.model_executor.kernels.mhc.warmup as _w8
        from vllm.model_executor.kernels.mhc.tilelang_kernels import compute_num_split as _cns8
        from vllm.utils.math_utils import cdiv as _cdiv8

        def _ds41_mhc_splits(input_size, num_tokens):
            splits = _cns8(64, input_size, _cdiv8(num_tokens, 64))
            if splits == 1:
                return 1
            if splits <= 4:
                return 4
            if splits >= _ms8 and _cdiv8(input_size, 64) % _ms8 == 0:
                return _ms8
            return 16
        _w8.compute_mhc_pre_num_splits = _ds41_mhc_splits
        print(f"[sitecustomize] DS41_MHC_SPLITS={_ms8}: mHC prenorm GEMM split cap raised from 16", file=sys.stderr)
except Exception as _e8:
    print(f"[sitecustomize] DS41_MHC_SPLITS hook failed: {_e8!r}", file=sys.stderr)
# DS41_DENSE_GEMV=1 (2026-09-29): replace Marlin W8A16 on the block-FP8 dense layers with sm120_dense.py (checkpoint layout,
# exact same dequantized weights): split-K Triton GEMV for decode rows, dequant + cuBLAS bf16 for prefill. No Marlin repack,
# so no extra VRAM. Composes with DENSE_HYBRID_M (applied to the layers it leaves alone).
try:
    import os as _os9
    if _os9.environ.get("DS41_DENSE_GEMV", "0") == "1":
        # per-layer: path only for weights with N*K <= DS41_DENSE_MAX_NK (the small low-rank / indexer projections where
        # Marlin reaches 80-400 GB/s); bigger layers keep Marlin (or DENSE_HYBRID_M's FlashInfer prefill, patched earlier)
        _nk9 = int(float(_os9.environ.get("DS41_DENSE_MAX_NK", "8e6")))
        # DS41_DENSE_ONE_COPY=1 (2026-09-30, lever 1; needs DENSE_HYBRID_M): the big layers (N*K > DS41_DENSE_MAX_NK) keep ONE
        # FP8 copy in the checkpoint layout instead of FlashInfer copy + Marlin repack (~3.3 GiB/rank): rows <= GEMV_MAX -> sm120 dense GEMV
        # GEMV, rows <= DENSE_HYBRID_M -> dequant + cuBLAS (W8A16 like Marlin), more rows -> FlashInfer MXFP8 on the same
        # weight tensor (swizzled scale copy only). The freed VRAM goes to hot experts (smaller host plan).
        _one9 = _os9.environ.get("DS41_DENSE_ONE_COPY", "0") == "1"
        _hm9 = int(_os9.environ.get("DENSE_HYBRID_M", "0") or 0)
        import torch as _t9, importlib.util as _iu9
        _sp9 = _iu9.spec_from_file_location("sm120_dense", _os9.environ.get("DS41_DENSE_PY", "/opt/recipe/kernels/sm120_dense.py"))
        _td9 = _iu9.module_from_spec(_sp9); _sp9.loader.exec_module(_td9)
        from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel as _MK9
        _mk9_pwal = _MK9.process_weights_after_loading
        _mk9_apply = _MK9.apply_weights
        _td9_n = [0, 0, 0]; _td9_shapes = set()

        def _td9_pwal(self, layer):
            w = layer.weight.data
            ok = w.dim() == 2 and w.dtype == _t9.float8_e4m3fn and w.shape[1] % 32 == 0
            if ok and w.shape[0] * w.shape[1] <= _nk9:
                N, K = w.shape
                s2d = layer.weight_scale.data[:N, :K // 32].contiguous()
                if s2d.dtype != _t9.uint8:
                    s2d = s2d.view(_t9.uint8)
                layer.weight = _t9.nn.Parameter(w.contiguous(), requires_grad=False)
                layer.weight_scale = _t9.nn.Parameter(s2d, requires_grad=False)
                layer._sm120_dense = True
                _td9_n[0] += 1
            elif ok and _one9 and _hm9 > 0 and w.shape[0] >= 128 and w.shape[1] >= 128:
                from vllm.model_executor.layers.quantization.utils.mxfp8_utils import swizzle_mxfp8_scale
                N, K = w.shape
                s_orig = layer.weight_scale.data[:N, :K // 32].contiguous()
                fi_s = swizzle_mxfp8_scale(s_orig, M=N, K=K).contiguous()
                s2d = s_orig.view(_t9.uint8) if s_orig.dtype != _t9.uint8 else s_orig
                b = getattr(layer, "bias", None)
                layer.weight = _t9.nn.Parameter(w.contiguous(), requires_grad=False)
                layer.weight_scale = _t9.nn.Parameter(s2d, requires_grad=False)
                layer._sm120_dense = True
                layer._ds41_fi = (fi_s, None if b is None else b.data.clone())
                _td9_n[2] += 1
            else:
                _mk9_pwal(self, layer); _td9_n[1] += 1
            if sum(_td9_n) in (1, 50, 100, 150, 200, 400):
                print(f"[sitecustomize] DS41_DENSE_GEMV: {_td9_n[0]} layers sm120 dense, {_td9_n[2]} one-copy (sm120 dense+FlashInfer), "
                      f"{_td9_n[1]} Marlin", file=sys.stderr)

        def _td9_apply(self, layer, x, bias=None):
            if getattr(layer, "_sm120_dense", False):
                rows = x.numel() // x.shape[-1]
                fi = getattr(layer, "_ds41_fi", None)
                if fi is not None and rows > _hm9:
                    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
                    from vllm.utils import flashinfer as _vfi9
                    N, K = layer.weight.shape; xs = x.shape
                    xq, xsc = mxfp8_e4m3_quantize(x.reshape(-1, K).contiguous(), is_sf_swizzled_layout=True)
                    out = _vfi9.mm_mxfp8(xq, layer.weight.t(), xsc, fi[0], out_dtype=x.dtype, backend="cutlass")
                    if bias is not None:
                        out = out + (fi[1] if fi[1] is not None else bias)
                    return out.view(*xs[:-1], N)
                key = (tuple(layer.weight.shape), rows <= _td9.GEMV_MAX, fi is not None)
                if key not in _td9_shapes and len(_td9_shapes) < 64:
                    _td9_shapes.add(key); print(f"[sitecustomize] DS41_DENSE_GEMV shape N,K={key[0]} gemv={key[1]} one_copy={key[2]}", file=sys.stderr)
                return _td9.linear(x, layer.weight, layer.weight_scale, bias)
            return _mk9_apply(self, layer, x, bias)

        _MK9.process_weights_after_loading = _td9_pwal
        _MK9.apply_weights = _td9_apply
        print("[sitecustomize] DS41_DENSE_GEMV: Marlin MXFP8 -> sm120 dense (GEMV decode / dequant+cuBLAS prefill)", file=sys.stderr)
except Exception as _e9:
    print(f"[sitecustomize] DS41_DENSE_GEMV hook failed: {_e9!r}", file=sys.stderr)
# DS41_FP8_LMHEAD=1 (2026-09-29): lm_head (bf16 [vocab/TP, hidden], read twice per decode step: target + DSpark) quantized
# once to FP8 e4m3 with power-of-two scales per (row, 32) and served by sm120_dense's GEMV (<= 64 rows) / dequant+cuBLAS.
# The bf16 weight is released after conversion (-~330 MB/rank). Conversion happens on the first eager call (profile run),
# keyed by the weight Parameter so a tied drafter head shares it.
try:
    import os as _os10
    if _os10.environ.get("DS41_FP8_LMHEAD", "0") == "1":
        import torch as _t10, importlib.util as _iu10
        _sp10 = _iu10.spec_from_file_location("sm120_dense_lm", "/opt/recipe/kernels/sm120_dense.py")
        _td10 = _iu10.module_from_spec(_sp10); _sp10.loader.exec_module(_td10)
        from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod as _UE10, ParallelLMHead as _PH10
        _ue10_apply = _UE10.apply
        _lm10 = {}
        _LMG10 = int(_os10.environ.get("DS41_LMHEAD_GEMV_MAX", "32") or 32)   # 2026-11-28: rows per lm_head GEMV call

        def _ds41_lm_apply(self, layer, x, bias=None):
            if not isinstance(layer, _PH10) or x.dim() < 1:
                return _ue10_apply(self, layer, x, bias)
            p = layer.weight; ent = _lm10.get(id(p))
            if ent is None:
                if _t10.cuda.is_current_stream_capturing() or p.data.dim() != 2 or p.data.shape[1] % 32:
                    return _ue10_apply(self, layer, x, bias)
                q, sc = _td10.quantize(p.data)
                ent = _lm10[id(p)] = (q, sc, tuple(p.data.shape))
                p.data = _t10.empty(0, dtype=p.data.dtype, device=p.data.device)
                _t10.cuda.empty_cache()
                print(f"[sitecustomize] DS41_FP8_LMHEAD: lm_head {ent[2]} -> fp8 e4m3 + e8m0/32", file=sys.stderr)
            return _td10.linear(x, ent[0], ent[1], bias, gemv_max=_LMG10, chunk_max=256)
        _UE10.apply = _ds41_lm_apply
        # nightly (2026-09-30): the first lm_head call can come inside CUDA-graph capture (no eager profile run when
        # --kv-cache-memory is set) -> graphs would bake the bf16 path, then the first eager call frees that weight. Convert
        # every ParallelLMHead right before capture instead.
        from vllm.v1.worker.gpu import model_runner as _mr10
        _cap10 = _mr10.GPUModelRunner.capture_model
        def _ds41_lm_then_capture(self, *a, **k):
            import gc
            for obj in gc.get_objects():
                try:
                    if not isinstance(obj, _PH10):
                        continue
                except Exception:
                    continue
                p = getattr(obj, "weight", None)
                if p is None or id(p) in _lm10 or p.data.dim() != 2 or p.data.shape[1] % 32 or not p.is_cuda:
                    continue
                q, sc = _td10.quantize(p.data)
                _lm10[id(p)] = (q, sc, tuple(p.data.shape))
                print(f"[sitecustomize] DS41_FP8_LMHEAD: lm_head {tuple(p.data.shape)} -> fp8 e4m3 + e8m0/32 (pre-capture)", file=sys.stderr)
                p.data = _t10.empty(0, dtype=p.data.dtype, device=p.data.device)
            _t10.cuda.empty_cache()
            return _cap10(self, *a, **k)
        _mr10.GPUModelRunner.capture_model = _ds41_lm_then_capture
        print("[sitecustomize] DS41_FP8_LMHEAD: enabled", file=sys.stderr)
except Exception as _e10:
    print(f"[sitecustomize] DS41_FP8_LMHEAD hook failed: {_e10!r}", file=sys.stderr)
# DS41_KEEP_SET=<json> (2026-09-29): emulate expert pruning (tacos4me Prune-2xRTX6K keep sets: {"<layer>"|"mtp.<i>": [kept ids]})
# by setting the router correction bias of every dropped expert to -1e30 (their mechanism) on the first eager router call,
# so top-k never selects it. For measuring what a prune costs in KL on our protocol; weights are untouched.
try:
    import os as _os11
    if _os11.environ.get("DS41_KEEP_SET"):
        import json as _js11, re as _re11, torch as _t11
        from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear as _GL11
        _ks11 = _js11.load(open(_os11.environ["DS41_KEEP_SET"])); _ks11_done = set(); _ks11_n = [0]
        _gl11_fwd = _GL11.forward
        def _ds41_keep_forward(self, x):
            if id(self) not in _ks11_done and not _t11.cuda.is_current_stream_capturing():
                _ks11_done.add(id(self)); pre = getattr(self, "prefix", "") or ""
                m = _re11.search(r"mtp\.(\d+)", pre); key = f"mtp.{m[1]}" if m else None
                if key is None and (m := _re11.search(r"layers\.(\d+)\.", pre)):
                    li = int(m[1]); key = str(li) if li < 40 else f"mtp.{li - 40}"
                keep = _ks11.get(key) if key else None
                b = getattr(self, "e_score_correction_bias", None)
                if keep is not None and b is not None:
                    drop = _t11.ones(b.shape[-1], dtype=_t11.bool, device=b.device); drop[_t11.tensor(keep, device=b.device)] = False
                    b.data[..., drop] = -1e30; _ks11_n[0] += 1
                    if _ks11_n[0] in (1, 40, 43):
                        print(f"[sitecustomize] DS41_KEEP_SET: masked {int(drop.sum())} experts in {_ks11_n[0]} gates (last {pre} -> {key})", file=sys.stderr)
                elif keep is not None:
                    print(f"[sitecustomize] DS41_KEEP_SET: {pre} has no correction bias; not masked", file=sys.stderr)
            return _gl11_fwd(self, x)
        _GL11.forward = _ds41_keep_forward
        print(f"[sitecustomize] DS41_KEEP_SET: {_os11.environ['DS41_KEEP_SET']}", file=sys.stderr)
except Exception as _e11:
    print(f"[sitecustomize] DS41_KEEP_SET hook failed: {_e11!r}", file=sys.stderr)

# (vLLM main with #58132 decoder replay) the replay sub-batch runs Marlin dense GEMMs on a (stream, ubatch, lane) that warmup
# never touched, so the locked WorkspaceManager asserts on the tiny 'marlin_locks' buffer. Allow such late keyed allocations when
# NOT capturing a CUDA graph (eager steps only; captured decode graphs keep their warmup-time resources). DS41_WS_LATE_ALLOC=0 = off.
try:
    import os as _os12
    if _os12.environ.get("DS41_WS_LATE_ALLOC", "1") == "1":
        import torch as _t12
        from vllm.v1.worker import workspace as _ws12

        _WM12 = next(c for c in vars(_ws12).values() if isinstance(c, type) and hasattr(c, "get_persistent_resource"))
        _gpr12 = _WM12.get_persistent_resource

        def _gpr_late(self, key, factory):
            if getattr(self, "_locked", False) and not _t12.cuda.is_current_stream_capturing():
                res = self._persistent_resources[self._get_workspace_id()]
                if key not in res:
                    res[key] = factory()
            return _gpr12(self, key, factory)

        _WM12.get_persistent_resource = _gpr_late
except Exception:
    pass

# (vLLM nightly + SM120 FlashInfer 0.7.0) CUDA-graph capture's dummy runs leave non-finite FP8 bytes in KV slots that
# short-context requests later read through masked sparse slots (the SM120 kernel loads V even for masked entries; 0 * NaN =
# NaN). Symptom: contexts < ~1K tokens decode garbage ('carecarecare'), prompts <= ~53 tokens even at the first token; eager or
# cudagraph_mode NONE were clean. Zero every KV tensor once after capture (nothing is cached yet). DS41_ZERO_KV_AFTER_CAPTURE=0 = off.
try:
    import os as _os14
    if _os14.environ.get("DS41_ZERO_KV_AFTER_CAPTURE", "1") == "1":
        from vllm.v1.worker.gpu import model_runner as _mr14
        _cap14 = _mr14.GPUModelRunner.capture_model
        def _ds41_capture_then_zero(self, *a, **k):
            r = _cap14(self, *a, **k)
            import torch as _t14
            n = 0
            for c in getattr(self, "kv_caches", []):
                if isinstance(c, _t14.Tensor):
                    c.zero_(); n += 1
            _t14.cuda.synchronize()
            print(f"[sitecustomize] DS41_ZERO_KV_AFTER_CAPTURE: zeroed {n} KV tensors after graph capture", file=sys.stderr)
            return r
        _mr14.GPUModelRunner.capture_model = _ds41_capture_then_zero
except Exception as _e14:
    print(f"[sitecustomize] DS41_ZERO_KV_AFTER_CAPTURE hook failed: {_e14!r}", file=sys.stderr)

# bisect (DS41_NO_DECODER_TRIM=1): keep #56227 (encoder-side SWA bounded replay: SWA KV out of the prefix cache, last window
# rebuilt after a hit) but switch off #58132's decoder-side trim (layers past the last KV source on the trailing window only).
try:
    import os as _os15
    if _os15.environ.get("DS41_NO_DECODER_TRIM", "0") == "1":
        from vllm.models.deepseek_v41.nvidia import model as _m15
        def _ds41_no_trim(self, vllm_config, cut):
            print("[sitecustomize] DS41_NO_DECODER_TRIM: decoder-side replay trim disabled (#56227 only)", file=sys.stderr)
            return False
        _m15.DeepseekV4Model._decoder_replay_supported = _ds41_no_trim
except Exception as _e15:
    print(f"[sitecustomize] DS41_NO_DECODER_TRIM hook failed: {_e15!r}", file=sys.stderr)

# (DS41_REPLAY_TOKENS=N) #56227 rebuilds sliding-window KV after a prefix hit by replaying only the hit's last `sliding_window`
# (128) tokens, whose own SWA windows are clamped at the replay start -> the rebuilt KV is approximate (error compounds through the
# encoder layers; exact needs ~layers x 127 tokens). Replay N >= window tokens instead. Scheduler (rewind) and worker (slot padding,
# SWA clamp) both read SlidingWindowMLASpec.prefix_replay_tokens, so they stay consistent; #58132's decoder trim keeps its own window.
try:
    import os as _os16
    _r16 = int(_os16.environ.get("DS41_REPLAY_TOKENS", "0"))
    if _r16 > 0:
        from vllm.v1 import kv_cache_interface as _kci16
        def _ds41_replay_tokens(self):
            return max(_r16, self.sliding_window) if self.bounded_replay else 0
        _kci16.SlidingWindowMLASpec.prefix_replay_tokens = property(_ds41_replay_tokens)
        print(f"[sitecustomize] DS41_REPLAY_TOKENS: prefix-hit replay = {_r16} tokens", file=sys.stderr)
except Exception as _e16:
    print(f"[sitecustomize] DS41_REPLAY_TOKENS hook failed: {_e16!r}", file=sys.stderr)

# debug (DS41_DUMP_LAYERS=<dir>): after every DeepseekV4DecoderLayer forward in an eager multi-token step (rank 0 only), keep the
# LAST row of each tensor output; when layer 0 starts a new forward, flush the previous one to <dir>/fwd-<n>.pt with the last position.
try:
    import os as _os17
    _dump17 = _os17.environ.get("DS41_DUMP_LAYERS", "")
    if _dump17:
        import torch as _t17
        from vllm.models.deepseek_v41.nvidia import model as _m17
        _fwd17 = _m17.DeepseekV4DecoderLayer.forward
        _init17 = _m17.DeepseekV4DecoderLayer.__init__
        def _ds41_init17(self, *a, **k):
            _init17(self, *a, **k)
            pre = k.get("prefix", a[1] if len(a) > 1 else "")
            try:
                self._ds41_lid = _m17.extract_layer_index(pre)
            except Exception:
                self._ds41_lid = -1
        _m17.DeepseekV4DecoderLayer.__init__ = _ds41_init17
        _st17 = {"n": 0, "rec": None, "pos": None}
        def _rank0():
            try:
                import torch.distributed as _d
                return not _d.is_initialized() or _d.get_rank() == 0
            except Exception:
                return True
        def _lid(self):
            return getattr(self, "_ds41_lid", -1)
        def _ds41_dump_fwd(self, x, positions, *a, **k):
            out = _fwd17(self, x, positions, *a, **k)
            try:
                if positions.shape[0] > 1 and not _t17.cuda.is_current_stream_capturing() and _rank0():
                    lid = _lid(self)
                    row = int(_t17.argmax(positions).item())      # last real token (robust to padded rows)
                    if lid == 0:
                        if _st17["rec"]:
                            _t17.save({"pos": _st17["pos"], "layers": _st17["rec"]}, f"{_dump17}/fwd-{_st17['n']:06d}.pt")
                            _st17["n"] += 1
                        _st17["rec"] = {}; _st17["pos"] = int(positions[row].item())
                    if _st17["rec"] is not None:
                        vals = []
                        for t in (out if isinstance(out, tuple) else (out,)):
                            t = t if isinstance(t, _t17.Tensor) else getattr(t, "data", None)
                            if isinstance(t, _t17.Tensor) and t.dim() >= 1 and t.shape[0] == positions.shape[0]:
                                vals.append(t[row].detach().float().cpu())
                        _st17["rec"][lid] = vals
            except Exception as _e:
                print(f"[sitecustomize] DS41_DUMP_LAYERS error: {_e!r}", file=sys.stderr)
            return out
        _m17.DeepseekV4DecoderLayer.forward = _ds41_dump_fwd
        print(f"[sitecustomize] DS41_DUMP_LAYERS -> {_dump17}", file=sys.stderr)
except Exception as _e17:
    print(f"[sitecustomize] DS41_DUMP_LAYERS hook failed: {_e17!r}", file=sys.stderr)
# DS41_MEMSNAP=<dir> (2026-09-30, lever 1 VRAM audit): a watcher thread in every process starts torch's allocator history
# recording (python stacks) as soon as CUDA is initialized there, so every live block -- weights, KV, workspaces, activations --
# carries its allocation stack. Create <dir>/memsnap.trigger after the workload, remove it -> each recording process dumps
# <dir>/memsnap-<pid>.pickle (segments with per-block frames + the last 1M alloc/free events). Analyze with memsnap_report.py.
try:
    import os as _os18
    _dir18 = _os18.environ.get("DS41_MEMSNAP")
    if _dir18:
        import threading as _th18, time as _tm18

        def _ds41_memsnap_watch():
            import torch as _t18
            rec = seen = False
            while True:
                _tm18.sleep(0.2 if not rec else 1.0)
                try:
                    if not _t18.cuda.is_initialized():
                        continue
                    if not rec:
                        _t18.cuda.memory._record_memory_history(max_entries=1000000, stacks="python")
                        rec = True
                        print(f"[sitecustomize] DS41_MEMSNAP: recording (pid {_os18.getpid()})", file=sys.stderr)
                        continue
                    trig = _os18.path.exists(f"{_dir18}/memsnap.trigger")
                    if trig:
                        seen = True
                    elif seen:
                        seen = False
                        snap = _t18.cuda.memory._snapshot()
                        import pickle as _pk18
                        with open(f"{_dir18}/memsnap-{_os18.getpid()}.pickle", "wb") as f:
                            _pk18.dump(snap, f)
                        pk = {d: (_t18.cuda.max_memory_allocated(d) >> 20, _t18.cuda.max_memory_reserved(d) >> 20) for d in range(_t18.cuda.device_count())}
                        print(f"[sitecustomize] DS41_MEMSNAP: dumped (pid {_os18.getpid()}) peak alloc/reserved MiB {pk}", file=sys.stderr)
                except Exception as _e:
                    print(f"[sitecustomize] DS41_MEMSNAP error: {_e!r}", file=sys.stderr)
                    _tm18.sleep(30)
        _th18.Thread(target=_ds41_memsnap_watch, daemon=True, name="ds41-memsnap").start()
except Exception as _e18:
    print(f"[sitecustomize] DS41_MEMSNAP hook failed: {_e18!r}", file=sys.stderr)
# DS41_OPROJ_DIAG (2026-09-30, default on in the test tree): print wo_a's runtime dtype/shape/quant method once per process at the
# first o_proj call. DS41_WOA_FP8=1: the SM120 path holds wo_a as bf16 (cuBLAS batched GEMM, 43 x ~29 us per decode step,
# 33.5 MB/layer/rank) although the checkpoint is FP8 x power-of-two block scales -> right before CUDA-graph capture, requantize it
# losslessly to FP8 + per-(row, 32) E8M0 (checked bit-exact, else left alone), free the bf16 copy, and serve o_proj's wo_a with
# sm120_dense2.gemv_grouped (<= 64 rows, graph-captured decode) or per-call dequant + bmm (prefill). Needs DS41_DENSE_PY=sm120_dense2.py.
try:
    import os as _os19
    if _os19.environ.get("DS41_OPROJ_DIAG", "1") == "1" or _os19.environ.get("DS41_WOA_FP8", "0") == "1":
        import importlib as _il19
        _done19 = [False]; _td19 = [None]
        _WOA_GEMV_MAX19 = int(_os19.environ.get("DS41_WOA_GEMV_MAX", "64") or 64)   # rows above 64 in 64-row chunks
        def _td2():
            if _td19[0] is None:
                import importlib.util as _iu19
                sp = _iu19.spec_from_file_location("sm120_dense_woa", _os19.environ.get("DS41_DENSE_PY", "/opt/recipe/kernels/sm120_dense2.py"))
                m = _iu19.module_from_spec(sp); sp.loader.exec_module(m); _td19[0] = m
            return _td19[0]
        def _wrap19(modname):
            try:
                m = _il19.import_module(modname)
            except Exception:
                return
            f0 = getattr(m, "deep_gemm_fp8_o_proj", None)
            if f0 is None or getattr(f0, "_ds4119", False):
                return
            import torch as _t19
            def f(o, positions, cos_sin_cache, wo_a, wo_b, *, n_groups, heads_per_group, nope_dim, rope_dim, o_lora_rank,
                  einsum_recipe, tma_aligned_scales):
                if not _done19[0]:
                    _done19[0] = True
                    w = wo_a.weight
                    print(f"[sitecustomize] DS41_OPROJ_DIAG: wo_a weight {tuple(w.shape)} {w.dtype} scale "
                          f"{[(n, tuple(getattr(wo_a, n).shape), getattr(wo_a, n).dtype) for n in ('weight_scale', 'weight_scale_inv') if hasattr(wo_a, n)]} "
                          f"quant_method {type(getattr(wo_a, 'quant_method', None)).__name__} o {tuple(o.shape) if hasattr(o, 'shape') else type(o).__name__} "
                          f"ds41_fp8 {hasattr(wo_a, '_ds41_q')}", file=sys.stderr)
                q = getattr(wo_a, "_ds41_q", None)
                if q is None or not isinstance(o, _t19.Tensor):
                    return f0(o, positions, cos_sin_cache, wo_a, wo_b, n_groups=n_groups, heads_per_group=heads_per_group,
                              nope_dim=nope_dim, rope_dim=rope_dim, o_lora_rank=o_lora_rank, einsum_recipe=einsum_recipe,
                              tma_aligned_scales=tma_aligned_scales)
                from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import fused_inv_rope_fp8_quant as _firq
                x, _ = _firq(o, positions, cos_sin_cache, n_groups=n_groups, heads_per_group=heads_per_group,
                                                  nope_dim=nope_dim, rope_dim=rope_dim, quant_group_size=einsum_recipe[2],
                                                  tma_aligned_scales=tma_aligned_scales, quantize=False)
                td = _td2(); rows = x.shape[0]
                if rows <= 64:
                    z = td.gemv_grouped(x if x.stride(-1) == 1 else x.contiguous(), q, wo_a._ds41_s, n_groups)
                elif rows <= _WOA_GEMV_MAX19:   # 2026-11-28: 64-row chunks through the grouped GEMV, never a per-call dequant
                    xc = x if x.stride(-1) == 1 else x.contiguous()
                    z = _t19.cat([td.gemv_grouped(xc[r:r + 64], q, wo_a._ds41_s, n_groups) for r in range(0, rows, 64)])
                else:
                    wb = td.dequant(q, wo_a._ds41_s).view(n_groups, o_lora_rank, -1)
                    z3 = _t19.empty((rows, n_groups, o_lora_rank), device=x.device, dtype=_t19.bfloat16)
                    _t19.bmm(x.transpose(0, 1), wb.transpose(1, 2), out=z3.transpose(0, 1)); z = z3.flatten(1)
                return wo_b(z)
            f._ds4119 = True
            m.deep_gemm_fp8_o_proj = f
        _wrap19("vllm.models.deepseek_v4.nvidia.ops.o_proj")
        _wrap19("vllm.models.deepseek_v41.nvidia.ops.o_proj")
        if _os19.environ.get("DS41_WOA_FP8", "0") == "1":
            from vllm.v1.worker.gpu import model_runner as _mr19
            _cap19 = _mr19.GPUModelRunner.capture_model
            def _ds41_woa_then_capture(self, *a, **k):
                import gc, torch as _t
                n = ok = 0; freed = 0; worst = 0.0
                for obj in gc.get_objects():
                    try:
                        if not isinstance(obj, _t.nn.Module) or not hasattr(obj, "wo_a") or not hasattr(obj, "n_local_groups"):
                            continue
                    except Exception:
                        continue
                    w = getattr(obj.wo_a, "weight", None)
                    if w is None or w.dtype != _t.bfloat16 or w.dim() != 2 or hasattr(obj.wo_a, "_ds41_q"):
                        continue
                    n += 1
                    q, sc, err = _td2().requantize_exact(w.data)
                    worst = max(worst, err)
                    if err == 0.0:
                        obj.wo_a._ds41_q = q; obj.wo_a._ds41_s = sc
                        freed += w.numel() * 2 - q.numel() - sc.numel()
                        w.data = _t.empty(0, dtype=w.dtype, device=w.device); ok += 1
                _t.cuda.empty_cache()
                print(f"[sitecustomize] DS41_WOA_FP8: {ok}/{n} wo_a -> fp8 (exact), max err {worst:g}, freed {freed / 2**30:.2f} GiB", file=sys.stderr)
                return _cap19(self, *a, **k)
            _mr19.GPUModelRunner.capture_model = _ds41_woa_then_capture
except Exception as _e19:
    print(f"[sitecustomize] DS41_OPROJ_DIAG/WOA_FP8 hook failed: {_e19!r}", file=sys.stderr)
# DS41_EMBED_HOST=1 (2026-09-30, lever 1 VRAM): right before CUDA-graph capture, move every VocabParallelEmbedding table (not the
# lm_head) to exact-size cudaHostRegister'd host memory behind a UVA alias (same mechanism as the EXL3 cold experts): token lookups
# gather ~10 KB/row over PCIe (80 MB per 8K prefill chunk, ~0.5 MB per decode step) and ~0.66 GiB/rank of VRAM goes to hot experts.
try:
    import os as _os20
    if _os20.environ.get("DS41_EMBED_HOST", "0") == "1":
        from vllm.v1.worker.gpu import model_runner as _mr20
        _cap20 = _mr20.GPUModelRunner.capture_model
        _keep20 = []
        class _CAI20:
            def __init__(self, ptr, shape):
                self.__cuda_array_interface__ = {"shape": tuple(shape), "typestr": "<i2", "data": (int(ptr), False), "version": 3, "strides": None}
        def _ds41_embed_then_capture(self, *a, **k):
            import gc, torch as _t
            from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding as _VE, ParallelLMHead as _PH
            seen = {}; moved = 0; nbytes = 0
            for obj in gc.get_objects():
                try:
                    if not isinstance(obj, _VE) or isinstance(obj, _PH):
                        continue
                except Exception:
                    continue
                w = getattr(obj, "weight", None)
                if w is None or not w.is_cuda or w.dtype not in (_t.bfloat16, _t.float16) or w.dim() != 2 or w.numel() == 0:
                    continue
                ptr = w.data_ptr()
                if ptr in seen:
                    w.data = seen[ptr]; continue
                host = _t.empty(w.shape, dtype=_t.int16, device="cpu")
                host.copy_(w.data.view(_t.int16).cpu())
                err = _t.cuda.cudart().cudaHostRegister(host.data_ptr(), host.numel() * 2, 3)
                if "success" not in str(err).lower() and str(err) != "0":
                    print(f"[sitecustomize] DS41_EMBED_HOST: cudaHostRegister failed {err}", file=sys.stderr); continue
                alias = _t.as_tensor(_CAI20(host.data_ptr(), host.shape), device=w.device).view(w.dtype)
                _keep20.append(host)
                seen[ptr] = alias; nbytes += w.numel() * w.element_size()
                w.data = alias; moved += 1
            _t.cuda.empty_cache()
            print(f"[sitecustomize] DS41_EMBED_HOST: {moved} embedding table(s) -> pinned host UVA, freed {nbytes / 2**30:.2f} GiB", file=sys.stderr)
            return _cap20(self, *a, **k)
        _mr20.GPUModelRunner.capture_model = _ds41_embed_then_capture
except Exception as _e20:
    print(f"[sitecustomize] DS41_EMBED_HOST hook failed: {_e20!r}", file=sys.stderr)
# DS41_INDEXER_BUF_MULT=<F> (2026-09-30, lever 1 VRAM): vLLM sizes the sparse-indexer prefill K-gather workspace as
# max_model_len * 40 entries x 132 B ("magic 40", sized for V3.2's many-request prefill batches) = 2.64 GiB/GPU at 512K. The chunk
# planner already splits a prefill whose gathered keys exceed the workspace (N constraint total_seq_lens <= workspace_size), and
# one request needs <= max_model_len entries, so F = max_num_seqs (8) holds eight full-length contexts per step (553 MB).
try:
    import os as _os21
    _f21 = int(_os21.environ.get("DS41_INDEXER_BUF_MULT", "0") or 0)
    if _f21 > 0:
        import importlib as _il21
        _ix21 = _il21.import_module("vllm.v1.attention.backends.mla.indexer")
        def _ds41_max_prefill_buffer_size(vllm_config):
            return vllm_config.model_config.max_model_len * _f21
        _ix21.get_max_prefill_buffer_size = _ds41_max_prefill_buffer_size
        _n21 = 1
        for _mn21 in ("vllm.models.deepseek_v41.attention", "vllm.models.deepseek_v4.attention"):
            try:
                _m21 = _il21.import_module(_mn21)
                if hasattr(_m21, "get_max_prefill_buffer_size"):
                    _m21.get_max_prefill_buffer_size = _ds41_max_prefill_buffer_size; _n21 += 1
            except Exception as _e:
                print(f"[sitecustomize] DS41_INDEXER_BUF_MULT: {_mn21} not patched: {_e!r}", file=sys.stderr)
        print(f"[sitecustomize] DS41_INDEXER_BUF_MULT={_f21}: indexer prefill K-gather workspace = max_model_len x {_f21} ({_n21} sites)", file=sys.stderr)
except Exception as _e21:
    print(f"[sitecustomize] DS41_INDEXER_BUF_MULT hook failed: {_e21!r}", file=sys.stderr)
# DS41_ROUTE_STATS=<dir> (2026-09-30, drafter-experts lever): count routed-expert selections per MoE gate (target 40 + DSpark 3), split
# decode (<= 64 rows, incl. graph padding rows) vs prefill, with DS4 selection = top-k of sqrt(softplus(logit)) + correction bias.
# Graph-safe (persistent GPU buffers allocated on the first eager call, index_add_ is captured). A thread dumps
# <dir>/route-stats-<pid>.pt ({gate prefix: float64 [2, E]}) every 60 s.
try:
    import os as _os22
    _dir22 = _os22.environ.get("DS41_ROUTE_STATS")
    if _dir22:
        import threading as _th22, time as _tm22, torch as _t22
        from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear as _GL22
        _rs22 = {}; _gl22_fwd = _GL22.forward
        def _ds41_rs_forward(self, x):
            out = _gl22_fwd(self, x)
            try:
                logits = out[0] if isinstance(out, tuple) else out
                if logits.dim() == 2 and logits.shape[0] > 0:
                    key = getattr(self, "prefix", "") or str(id(self))
                    buf = _rs22.get(key)
                    if buf is None:
                        if _t22.cuda.is_current_stream_capturing():
                            return out
                        buf = _rs22[key] = _t22.zeros(2, logits.shape[1], dtype=_t22.float64, device=logits.device)
                    k = 3 if logits.shape[1] <= 128 else 6
                    b = getattr(self, "e_score_correction_bias", None)
                    sc = _t22.sqrt(_t22.nn.functional.softplus(logits.float()))
                    if b is not None:
                        sc = sc + b.float()
                    idx = sc.topk(k, dim=-1).indices.reshape(-1)
                    buf[0 if logits.shape[0] <= 64 else 1].index_add_(0, idx, _t22.ones(idx.shape, dtype=_t22.float64, device=idx.device))
            except Exception as _e:
                print(f"[sitecustomize] DS41_ROUTE_STATS error: {_e!r}", file=sys.stderr)
            return out
        _GL22.forward = _ds41_rs_forward
        def _ds41_rs_dump():
            while True:
                _tm22.sleep(60)
                try:
                    if _rs22:
                        snap = {k: v.detach().cpu() for k, v in list(_rs22.items())}
                        _t22.save(snap, f"{_dir22}/route-stats-{_os22.getpid()}.pt.tmp")
                        _os22.replace(f"{_dir22}/route-stats-{_os22.getpid()}.pt.tmp", f"{_dir22}/route-stats-{_os22.getpid()}.pt")
                except Exception as _e:
                    print(f"[sitecustomize] DS41_ROUTE_STATS dump error: {_e!r}", file=sys.stderr)
        _th22.Thread(target=_ds41_rs_dump, daemon=True, name="ds41-route-stats").start()
        print(f"[sitecustomize] DS41_ROUTE_STATS -> {_dir22}", file=sys.stderr)
except Exception as _e22:
    print(f"[sitecustomize] DS41_ROUTE_STATS hook failed: {_e22!r}", file=sys.stderr)
# DS41_INDEXER_EXPAND_CAP=1 (2026-09-30, VRAM): the sparse-indexer metadata builder allocates expanded_block_table_buffer as
# [max_num_batched_tokens, block_table_width] int32 per builder (4 builders; ~0.375 GiB each at 16K chunks x 512K context), but only
# decode tokens ever use it (rows sliced to num_decode_tokens; requests with query_len <= next_n = 1 + spec tokens are decodes).
# Cap it at 2 x max_num_seqs x next_n rows (>= 64).
try:
    import os as _os23
    if _os23.environ.get("DS41_INDEXER_EXPAND_CAP", "0") == "1":
        import torch as _t23
        from vllm.v1.attention.backends.mla import indexer as _ix23
        _B23 = _ix23.DeepseekV32IndexerMetadataBuilder; _init23 = _B23.__init__; _n23 = [0, 0]
        def _ds41_ix_init(self, *a, **k):
            _init23(self, *a, **k)
            buf = getattr(self, "expanded_block_table_buffer", None)
            try:
                sc = self.vllm_config.scheduler_config
                next_n = int(getattr(self, "num_speculative_tokens", 0) or 0) + 1
                cap = max(64, 2 * int(sc.max_num_seqs) * next_n)
                if buf is not None and buf.shape[0] > cap:
                    _n23[1] += (buf.shape[0] - cap) * buf.shape[1] * buf.element_size()
                    self.expanded_block_table_buffer = _t23.zeros((cap, buf.shape[1]), dtype=buf.dtype, device=buf.device)
                    del buf; _t23.cuda.empty_cache(); _n23[0] += 1
                    print(f"[sitecustomize] DS41_INDEXER_EXPAND_CAP: expanded_block_table_buffer -> {cap} rows ({_n23[0]} builders, "
                          f"freed {_n23[1] / 2**30:.2f} GiB)", file=sys.stderr)
            except Exception as _e:
                print(f"[sitecustomize] DS41_INDEXER_EXPAND_CAP error: {_e!r}", file=sys.stderr)
        _B23.__init__ = _ds41_ix_init
except Exception as _e23:
    print(f"[sitecustomize] DS41_INDEXER_EXPAND_CAP hook failed: {_e23!r}", file=sys.stderr)
# DS41_ROPE_CAP=1 (2026-09-30, VRAM): DeepseekScalingRotaryEmbedding / DeepseekV4ScalingRotaryEmbedding materialize fp32 cos/sin for
# original_max_pos x YaRN factor (65536 x 16 = 1M positions, 0.25 GiB per cache) regardless of max_model_len. Run the ORIGINAL
# _compute_cos_sin_cache with max_position_embeddings temporarily lowered so it covers max_model_len + 8192 positions (identical
# arithmetic per row -> identical values for every reachable position), then restore the attribute.
# FIX 2026-09-30 18:00: _compute_inv_freq also reads max_position_embeddings (YaRN correction range), so the first version changed
# 11 of 32 rope frequencies of the compressed layers. inv_freq is now computed first with the original value and pinned while the
# shorter table is built; the hook asserts the capped table equals the first rows of a full-length computation on a sample.
try:
    import os as _os24
    if _os24.environ.get("DS41_ROPE_CAP", "0") == "1":
        import math as _m24, torch as _t24
        from vllm.model_executor.layers.rotary_embedding import deepseek_scaling_rope as _dr24
        def _ds41_rope_wrap(cls):
            orig = cls.__dict__.get("_compute_cos_sin_cache")
            if orig is None:
                return
            def _capped(self):
                try:
                    from vllm.config import get_current_vllm_config
                    cap = int(get_current_vllm_config().model_config.max_model_len) + 8192
                except Exception:
                    cap = 0
                mp, sf = self.max_position_embeddings, self.scaling_factor
                if cap <= 8192 or mp * sf <= cap:
                    return orig(self)
                inv = self._compute_inv_freq(sf)             # YaRN correction range from the ORIGINAL max_position_embeddings
                self._compute_inv_freq = lambda _sf, _inv=inv: _inv
                self.max_position_embeddings = int(_m24.ceil(cap / sf))
                try:
                    cache = orig(self)
                finally:
                    self.max_position_embeddings = mp
                    del self._compute_inv_freq
                ref = type(self)._compute_inv_freq(self, sf)
                assert _t24.equal(ref, inv), "DS41_ROPE_CAP: inv_freq changed"
                _p = _t24.tensor([0, 1, 4095, cache.shape[0] - 1], device=inv.device, dtype=_t24.float32)
                _f = _t24.einsum("i,j -> ij", _p, inv)
                _row = _t24.cat((_f.cos() * self.mscale, _f.sin() * self.mscale), dim=-1)
                assert _t24.equal(_row, cache[_p.long()]), "DS41_ROPE_CAP: capped cos/sin rows differ from the full table"
                print(f"[sitecustomize] DS41_ROPE_CAP: {cls.__name__} cos/sin cache {int(mp * sf)} -> {cache.shape[0]} positions", file=sys.stderr)
                return cache
            cls._compute_cos_sin_cache = _capped
        for _c24 in ("DeepseekScalingRotaryEmbedding", "DeepseekV4ScalingRotaryEmbedding"):
            if hasattr(_dr24, _c24):
                _ds41_rope_wrap(getattr(_dr24, _c24))
except Exception as _e24:
    print(f"[sitecustomize] DS41_ROPE_CAP hook failed: {_e24!r}", file=sys.stderr)
# woa_actq_hook.py (2026-10-17): DeepSeek-V4.1-Flash-1017's reference model (inference/model.py) quantizes the attention output
# o to FP8 and back before the grouped wo_a projection (act_quant(o, 32, "ue8m0", inplace=True): per 32 values, scale =
# 2^ceil(log2(max(amax, 1e-4) / 448)), clamp to +-448, round through float8_e4m3fn), in the main attention and in the DSpark drafter.
# vLLM does the same implicitly on SM100 (FP8 wo_a einsum, 128-value blocks), but on SM120 wo_a runs in bf16 on the un-rounded o.
# DS41_WOA_ACTQ=<block> (32 = the reference) wraps fused_inv_rope_fp8_quant: whenever it returns un-quantized o (quantize=False, the
# SM120 path, which both upstream's bf16 bmm and our DS41_WOA_FP8 GEMV consume) the output is rounded through FP8 as above.
# Pure torch ops, so it is captured into CUDA graphs. DS41_WOA_ACTQ_DISABLE_FILE=<path>: skipped while that file exists (eager only;
# used to score the reference with and without the rounding on one server).
try:
    import os as _osA
    _blkA = int(_osA.environ.get("DS41_WOA_ACTQ", "0") or 0)
    if _blkA:
        import importlib as _ilA, sys as _sysA, torch as _tA
        _offA = _osA.environ.get("DS41_WOA_ACTQ_DISABLE_FILE", "")

        def _ds41_fp8_qdq(x, blk=_blkA):
            shp = x.shape
            xf = x.float().reshape(-1, blk)
            amax = xf.abs().amax(-1, keepdim=True).clamp_min(1e-4)
            s = _tA.exp2(_tA.ceil(_tA.log2(amax * (1.0 / 448.0))))
            y = ((xf / s).clamp(-448.0, 448.0).to(_tA.float8_e4m3fn).float() * s).to(x.dtype)
            return y.reshape(shp)

        # DS41_WOA_ACTQ_TRITON=1 (2026-10-19, DS4.1-1017 profile): the torch version above is ~12 eager kernels per layer (decode
        # ~1.2 ms per verify step; prefill: fp32 copies of a [tokens, 16384] tensor per layer, ~0.5 s of a 34K prefill). One Triton
        # pass instead, with the reference kernel's exact scale rule (DeepSeek inference/kernel.py fast_round_scale: 2^(exponent of
        # amax/448 + (mantissa != 0)), bit arithmetic, no log2/ceil rounding) and the same clamp + RNE e4m3 round trip.
        if _osA.environ.get("DS41_WOA_ACTQ_TRITON", "0") == "1" and _blkA == 32:
            import triton as _trA, triton.language as _tlA

            @_trA.jit
            def _ds41_actq_kernel(x_ptr, y_ptr, NG, BLK: _tlA.constexpr, G: _tlA.constexpr):
                g = _tlA.program_id(0) * G + _tlA.arange(0, G)
                m = g < NG
                offs = g[:, None] * BLK + _tlA.arange(0, BLK)[None, :]
                x = _tlA.load(x_ptr + offs, mask=m[:, None], other=0.0).to(_tlA.float32)
                v = _tlA.maximum(_tlA.max(_tlA.abs(x), axis=1), 1e-4) * (1.0 / 448.0)
                b = v.to(_tlA.int32, bitcast=True)
                e = ((b >> 23) & 0xFF) + ((b & 0x7FFFFF) != 0).to(_tlA.int32)        # biased exponent of the scale
                s = (e << 23).to(_tlA.float32, bitcast=True)
                inv = ((254 - e) << 23).to(_tlA.float32, bitcast=True)              # exact 1 / s
                q = _tlA.minimum(_tlA.maximum(x * inv[:, None], -448.0), 448.0).to(_tlA.float8e4nv).to(_tlA.float32) * s[:, None]
                _tlA.store(y_ptr + offs, q.to(y_ptr.dtype.element_ty), mask=m[:, None])

            def _ds41_fp8_qdq(x, blk=_blkA):
                # in place (as the reference's act_quant(o, inplace=True)): each program reads its groups before writing them, and
                # no extra memory -- the torch version's fp32 temporaries (~3 GB per 16K-token prefill chunk) OOMed the 1M config
                xc = x if x.is_contiguous() else x.contiguous()
                ng = xc.numel() // blk
                _ds41_actq_kernel[((ng + 63) // 64,)](xc, xc, ng, BLK=blk, G=64)
                return xc.view(x.shape)
            print("[sitecustomize] DS41_WOA_ACTQ_TRITON: one fused Triton pass (reference scale rule)", file=_sysA.stderr)

        _defmod = _ilA.import_module("vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant")
        _origA = _defmod.fused_inv_rope_fp8_quant

        def _ds41_firq(o, *a, **k):
            x, s = _origA(o, *a, **k)
            if not k.get("quantize", True) and not (_offA and _osA.path.exists(_offA)):
                x = _ds41_fp8_qdq(x)
            return x, s

        _ds41_firq._ds41_actq = True
        _defmod.fused_inv_rope_fp8_quant = _ds41_firq
        _n = 0
        for _mn in ("vllm.models.deepseek_v4.nvidia.ops.o_proj", "vllm.models.deepseek_v41.nvidia.ops.o_proj",
                    "vllm.models.deepseek_v41.nvidia.dspark", "vllm.models.deepseek_v41.attention", "vllm.models.deepseek_v4.attention"):
            try:
                _m = _ilA.import_module(_mn)
            except Exception:
                continue
            if getattr(_m, "fused_inv_rope_fp8_quant", None) is _origA:
                _m.fused_inv_rope_fp8_quant = _ds41_firq; _n += 1
        print(f"[sitecustomize] DS41_WOA_ACTQ={_blkA}: o rounded through FP8 before wo_a ({_n} importers patched)", file=_sysA.stderr)
except Exception as _eA:
    print(f"[sitecustomize] DS41_WOA_ACTQ hook failed: {_eA!r}", flush=True)

# ---- appended by make_sitecustomize.sh from fusion_hooks.py (7b23ca08fd0e) ----
# ===== fusion hooks (2026-10-19): DS4.1-1017 decode-glue fusions (TP2, SM120, DSpark verify steps) =====
# Appended to a copy of the base sitecustomize (make_sitecustomize.sh); shares that module's globals (the DS41_ROUTER_SPLITK
# kernels, the DS41_WOA_ACTQ wrapper). Every knob is independent, default off, and bit-exact by construction (same per-element
# arithmetic and the same summation order as the kernels it replaces; test_fusion.py checks that on the GPU):
#  DS41_FUSE_ROUTER=1  router split-K reduce + dsv4_topk -> ONE kernel. GateLinear (inside an eligible MoE runner) launches only the
#                      split-K partials and returns an unfilled logits tensor; fused_topk_bias, the only consumer on that path, sums
#                      the partials in split order (= _ds41_router_reduce) and runs dsv4_topk's exact top-6 in the same program.
#                      Any other consumer path flushes with the original reduce first. Needs DS41_ROUTER_SPLITK=1.
#  DS41_FUSE_HCPREP=1  EXL3 host-cache hotness count (torch.remainder + index_add_: 2 launches) folded into the fused routing prep
#                      (prep2 already builds the same histogram), and prep's sort width = next_pow2(tokens*topk) (was always 512).
#                      Needs EXL3_FUSED_PREP=1 EXL3_PREP_IO=1 (the patched vllm-exl3 plugin) and EXL3_HOST_CACHE > 0 for the count part.
#  DS41_FUSE_IDX=1     sparse-MLA decode index glue: compute_global_topk_indices_and_lens + the two DS41_PAD_FIX torch.where chains
#                      (7 launches per compressed layer, 3 per SWA-only layer) -> ONE kernel per layer.
#  DS41_FUSE_OPROJ=1   o_proj prologue: inverse RoPE + DS41_WOA_ACTQ fp8 round trip in one kernel writing the [G, T, D] buffer the
#                      grouped wo_a GEMV reads through strides (the actq path's .contiguous() copy and separate actq launch go away).
#                      Needs DS41_WOA_ACTQ=32 DS41_WOA_ACTQ_TRITON=1.
# All paths: decode/verify sizes only (<= 64 tokens, fixed shapes per CUDA-graph capture size, no host syncs); anything else takes
# the original code. DS41_FUSE_LOG=0 silences the one-line install/first-use messages.
try:
    import os as _osF, sys as _sysF

    def _thf_log(msg):
        if _osF.environ.get("DS41_FUSE_LOG", "1") != "0":
            print(f"[sitecustomize] {msg}", file=_sysF.stderr, flush=True)

    _THF_NS = {}

    # n216: dead-row gate for the fused routing prep. on = a target FULL graph is being captured (set by n216_hooks);
    # dead = int8 [512] device buffer read inside the graph (row r != 0: the row's routes go to the sentinel expert);
    # ctr = int64 cell counting the pairs dropped this way. Off (the default): the shipped prep, bit for bit.
    _N216 = {"on": False, "dead": None, "ctr": None, "sites": 0}

    def _thf_build():
        """Triton kernels + launchers (no vLLM patching; test_fusion.py imports this module and calls it directly)."""
        if _THF_NS:
            return _THF_NS
        import torch, triton, triton.language as tl

        # ---- K1: router split-K partial sum + dsv4_topk (vllm/model_executor/layers/fused_moe/router/dsv4_topk.py) ----------
        @triton.jit
        def _thf_route_topk(part_ptr, logits_ptr, correction_bias_ptr, topk_weights_ptr, topk_ids_ptr, routed_scaling_factor,
                            input_ids_ptr, bias_vl_ptr, image_sentinel_lo, MN,
                            S: tl.constexpr, CH: tl.constexpr, NUM_EXPERTS: tl.constexpr, BLOCK_N: tl.constexpr,
                            HAS_VL: tl.constexpr):
            row = tl.program_id(0)
            expert_offsets = tl.arange(0, BLOCK_N)
            expert_mask = expert_offsets < NUM_EXPERTS
            bias = tl.load(correction_bias_ptr + expert_offsets, mask=expert_mask, other=0.0).to(tl.float32)
            if HAS_VL:
                token_id = tl.load(input_ids_ptr + row).to(tl.int64)
                bias_vl = tl.load(bias_vl_ptr + expert_offsets, mask=expert_mask, other=0.0).to(tl.float32)
                is_image = (token_id >= image_sentinel_lo) & (token_id < image_sentinel_lo + 5)
                bias = tl.where(is_image, bias_vl, bias)
            # = _ds41_router_reduce: acc = 0, acc += partial[s] for s = 0..S-1 (fp32, same order); CH loads issued back to back
            acc = tl.zeros([BLOCK_N], dtype=tl.float32)
            src = part_ptr + row * NUM_EXPERTS + expert_offsets
            for s0 in range(0, S, CH):
                for j in tl.static_range(CH):
                    acc += tl.load(src + (s0 + j) * MN, mask=expert_mask, other=0.0)
            tl.store(logits_ptr + row * NUM_EXPERTS + expert_offsets, acc, mask=expert_mask)   # router_logits stay valid
            logits = acc
            # ---- verbatim _dsv4_topk_kernel from here (PDL hooks dropped) ----
            weights = tl.sqrt(tl.where(logits > 20.0, logits, tl.log(1.0 + tl.exp(logits))))
            current = tl.where(expert_mask, weights + bias, -float("inf"))
            current = tl.where(current == current, current, -1e30)
            topk_offsets = tl.arange(0, 8)
            selected_weights = tl.zeros([8], dtype=tl.float32)
            selected_ids = tl.zeros([8], dtype=tl.int32)
            for slot in tl.static_range(6):
                max_value = tl.max(current, axis=0)
                candidate = tl.where(current == max_value, expert_offsets, NUM_EXPERTS)
                expert_id = tl.min(candidate, axis=0).to(tl.int32)
                selected_weight = tl.sum(tl.where(expert_offsets == expert_id, weights, 0.0), axis=0)
                is_slot = topk_offsets == slot
                selected_weights = tl.where(is_slot, selected_weight, selected_weights)
                selected_ids = tl.where(is_slot, expert_id, selected_ids)
                current = tl.where(expert_offsets == expert_id, -float("inf"), current)
            weight_sum = tl.sum(selected_weights, axis=0)
            selected_weights *= routed_scaling_factor / tl.where(weight_sum > 0.0, weight_sum, 1.0)
            output_mask = topk_offsets < 6
            output_offsets = row * 6 + topk_offsets
            tl.store(topk_weights_ptr + output_offsets, selected_weights, mask=output_mask)
            tl.store(topk_ids_ptr + output_offsets, selected_ids, mask=output_mask)

        def route_topk(part, out, correction_bias, indices_dtype, routed_scaling_factor, input_ids=None, bias_vl=None,
                       image_sentinel_lo=0):
            """part [S, M, N] fp32 split-K partials -> out [M, N] fp32 logits (filled) + dsv4_topk's (weights, ids)."""
            S, M, N = part.shape
            has_vl = bias_vl is not None and image_sentinel_lo > 0
            if bias_vl is not None:                                       # = dsv4_topk's checks
                assert input_ids is not None, "bias_vl routing requires input_ids"
                assert bias_vl.dtype == torch.float32 and bias_vl.is_contiguous() and bias_vl.shape == (N,)
                assert input_ids.is_contiguous()
            w = out.new_empty((M, 6), dtype=torch.float32)
            ids = out.new_empty((M, 6), dtype=indices_dtype)
            ch = next(c for c in (8, 10, 5, 4, 2, 1) if S % c == 0)
            _thf_route_topk[(M,)](part, out, correction_bias, w, ids, routed_scaling_factor, input_ids, bias_vl, image_sentinel_lo,
                                  M * N, S=S, CH=ch, NUM_EXPERTS=N, BLOCK_N=triton.next_power_of_2(N), HAS_VL=has_vl, num_warps=1)
            return w, ids

        # ---- K2: EXL3 fused routing prep (the plugin's _prep2) + host-cache hotness count ------------------------------------
        @triton.jit
        def _thf_prep3(ids_ptr, w_ptr, cold_ptr, cnt_ptr, tok_ptr, ws_ptr, hot_ptr, cc_ptr, N, n_exp, x_ptr, xh_ptr, out_ptr, XN, CH,
                       acc_ptr, dead_ptr, dctr_ptr, TOPK: tl.constexpr, BLOCK: tl.constexpr, EB: tl.constexpr,
                       HAS_COLD: tl.constexpr, CB: tl.constexpr, HAS_ACC: tl.constexpr, HAS_DEAD: tl.constexpr):
            pid = tl.program_id(0)
            if pid == 0:
                i = tl.arange(0, BLOCK)
                m = i < N
                e = tl.load(ids_ptr + i, mask=m, other=0).to(tl.int32)
                e = tl.where((e < 0) | (e >= n_exp), n_exp, e)
                if HAS_DEAD:   # n216: a dead row's pairs go to the sentinel expert, exactly as padding ids do
                    dead = tl.load(dead_ptr + i // TOPK, mask=m, other=0) != 0
                    e = tl.where(dead, n_exp, e)
                    tl.atomic_add(dctr_ptr, tl.sum(dead.to(tl.int64)))
                key = tl.where(m, e * BLOCK + i, (EB - 1) * BLOCK + i)     # unique keys: (expert, pair) order for any BLOCK >= N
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
                if HAS_ACC:
                    # = _HostExpertCache.count: acc[li].index_add_(0, remainder(ids, n + 1), 1.0) -- the same histogram (id -1 ->
                    # column n = n_exp); integer-valued fp32 adds are exact, and acc is zeroed every EXL3_HOST_CACHE_EVERY steps
                    a = tl.load(acc_ptr + j, mask=jm, other=0.0)
                    tl.store(acc_ptr + j, a + hist.to(tl.float32), mask=jm)
            else:
                base = (pid - 1) * CH
                for o in range(0, CH, CB):
                    k = base + o + tl.arange(0, CB)
                    km = k < XN
                    xv = tl.load(x_ptr + k, mask=km, other=0.0)
                    tl.store(xh_ptr + k, xv.to(tl.float16), mask=km)
                    tl.store(out_ptr + k, tl.zeros((CB,), dtype=tl.float32), mask=km)

        def prep3(ids, weights, n_exp, cold_mask, x2d, acc_row=None):
            """= the plugin's _ds41_fused_prep2 (same returns, bit-identical) + optional acc_row += histogram(ids)."""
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
            dn = _N216["dead"] if _N216["on"] else None
            has_dead = dn is not None and tokens <= int(dn.numel()) and dn.device == dev and _N216["ctr"] is not None
            if has_dead:
                _N216["sites"] += 1
            _thf_prep3[(1 + P,)](ids.reshape(-1), weights.reshape(-1), cold_mask if has_cold else cnt, cnt, tok, ws, hot, cc, N, n_exp,
                                 x2d, xh, out, XN, CH, acc_row if acc_row is not None else cnt, dn if has_dead else cnt,
                                 _N216["ctr"] if has_dead else cnt, TOPK=int(ids.shape[-1]),
                                 BLOCK=max(32, triton.next_power_of_2(N)), EB=512, HAS_COLD=has_cold, CB=1024,
                                 HAS_ACC=acc_row is not None, HAS_DEAD=has_dead, num_warps=4)
            return cnt, tok, ws, (cc if has_cold else None), (hot if has_cold else None), out, xh

        # ---- K3: sparse-MLA decode index glue (cache_utils.compute_global_topk_indices_and_lens + flashinfer_sparse pad fix) ---
        @triton.jit
        def _thf_idx_glue(gidx_ptr, lens_ptr, topk_ptr, topk_stride, tok2req_ptr, bt_ptr, bt_stride, valid_ptr, swa_ptr, swa_out_ptr,
                          SW, TOPK: tl.constexpr, BLOCK: tl.constexpr, block_size: tl.constexpr, HAS_EXTRA: tl.constexpr,
                          SW_BLOCK: tl.constexpr):
            t = tl.program_id(0)
            if HAS_EXTRA:
                is_valid_token = tl.load(valid_ptr + t)
                req_idx = tl.load(tok2req_ptr + t)
                offset = tl.arange(0, BLOCK)
                mask = offset < TOPK
                local_idx = tl.load(topk_ptr + t * topk_stride + offset, mask=mask, other=-1)
                is_valid = local_idx >= 0
                block_indices = local_idx // block_size
                block_numbers = tl.load(bt_ptr + req_idx * bt_stride + block_indices, mask=mask & is_valid)
                block_offsets = local_idx % block_size
                slot_ids = block_numbers * block_size + block_offsets
                slot_ids = tl.where(is_valid, slot_ids, -1)
                count = tl.sum(is_valid.to(tl.int32), axis=0)
                # DS41_PAD_FIX: where(idx < 0, idx[..., :1].clamp(min=0), idx); every lane but 0 is >= -1, so max = slot_ids[0]
                first = tl.max(tl.where(offset == 0, slot_ids, -1), axis=0)
                slot_ids = tl.where(slot_ids < 0, tl.maximum(first, 0), slot_ids)
                tl.store(gidx_ptr + t * TOPK + offset, slot_ids, mask=mask)
                tl.store(lens_ptr + t, tl.where(is_valid_token, count, 0))
            so = tl.arange(0, SW_BLOCK)
            sm = so < SW
            sv = tl.load(swa_ptr + t * SW + so, mask=sm, other=0)
            s0 = tl.load(swa_ptr + t * SW)
            sv = tl.where(sv < 0, tl.maximum(s0, 0), sv)
            tl.store(swa_out_ptr + t * SW + so, sv, mask=sm)

        def idx_glue(swa_indices, topk_indices=None, token_to_req_indices=None, block_table=None, block_size=0, is_valid_token=None):
            """-> (swa_fixed like swa_indices, global [T, 1, topk] or None, lens [T] or None); T = rows of swa_indices."""
            W = int(swa_indices.shape[-1]); T = swa_indices.numel() // W
            swa_out = torch.empty_like(swa_indices)
            has_extra = topk_indices is not None
            if has_extra:
                topk = int(topk_indices.shape[-1])
                gidx = torch.empty((T, topk), dtype=topk_indices.dtype, device=topk_indices.device)
                lens = torch.empty(T, dtype=torch.int32, device=topk_indices.device)
                _thf_idx_glue[(T,)](gidx, lens, topk_indices, topk_indices.stride(0), token_to_req_indices, block_table,
                                    block_table.stride(0), is_valid_token, swa_indices, swa_out, W, TOPK=topk,
                                    BLOCK=triton.next_power_of_2(topk), block_size=block_size, HAS_EXTRA=True,
                                    SW_BLOCK=triton.next_power_of_2(W), num_warps=4)
                return swa_out, gidx.view(T, 1, topk), lens
            _thf_idx_glue[(T,)](swa_out, swa_out, swa_out, 0, swa_out, swa_out, 0, swa_out, swa_indices, swa_out, W, TOPK=1, BLOCK=1,
                                block_size=1, HAS_EXTRA=False, SW_BLOCK=triton.next_power_of_2(W), num_warps=4)
            return swa_out, None, None

        # ---- K4: inverse RoPE (fused_inv_rope_fp8_quant, quantize=False) + DS41_WOA_ACTQ (woa_actq_hook Triton rule) -------------
        @triton.jit
        def _thf_invrope_actq(o_ptr, positions_ptr, cos_sin_cache_ptr, out_ptr, heads_per_group: tl.constexpr, o_stride_token,
                              o_stride_head, cache_stride_pos, out_stride_group, out_stride_token, HEAD_DIM: tl.constexpr,
                              NOPE_DIM: tl.constexpr, HALF_ROPE: tl.constexpr, BLK: tl.constexpr):
            pid_token = tl.program_id(0).to(tl.int64)
            pid_gh = tl.program_id(1).to(tl.int64)
            o_stride_token = o_stride_token.to(tl.int64)
            o_stride_head = o_stride_head.to(tl.int64)
            cache_stride_pos = cache_stride_pos.to(tl.int64)
            out_stride_group = out_stride_group.to(tl.int64)
            out_stride_token = out_stride_token.to(tl.int64)
            g = pid_gh // heads_per_group
            head_in_group = pid_gh % heads_per_group
            input_base = o_ptr + pid_token * o_stride_token + pid_gh * o_stride_head
            offsets = tl.arange(0, HEAD_DIM)
            x = tl.load(input_base + offsets).to(tl.float32)
            # ---- verbatim inverse RoPE of FusedInvRopeFP8QuantKernel ----
            rope_abs_start: tl.constexpr = NOPE_DIM
            pos = tl.load(positions_ptr + pid_token)
            cache_base = cos_sin_cache_ptr + pos * cache_stride_pos
            is_rope = offsets >= rope_abs_start
            rope_local = offsets - rope_abs_start
            x_partner = tl.load(input_base + (offsets ^ 1), mask=is_rope, other=0.0).to(tl.float32)
            cs_idx = tl.maximum(rope_local >> 1, 0)
            cos_v = tl.load(cache_base + cs_idx, mask=is_rope, other=1.0)
            sin_v = tl.load(cache_base + HALF_ROPE + cs_idx, mask=is_rope, other=0.0)
            x_add = x * cos_v + x_partner * sin_v
            x_sub = x * cos_v - x_partner * sin_v
            is_even = (rope_local & 1) == 0
            rotated = tl.where(is_even, x_add, x_sub)
            x = tl.where(is_rope, rotated, x)
            # ---- the unfused path stores bf16 here; DS41_WOA_ACTQ then reads that bf16 back (woa_actq_hook _ds41_actq_kernel) ----
            xq = tl.reshape(x.to(tl.bfloat16).to(tl.float32), (HEAD_DIM // BLK, BLK))
            v = tl.maximum(tl.max(tl.abs(xq), axis=1), 1e-4) * (1.0 / 448.0)
            b = v.to(tl.int32, bitcast=True)
            e = ((b >> 23) & 0xFF) + ((b & 0x7FFFFF) != 0).to(tl.int32)
            s = (e << 23).to(tl.float32, bitcast=True)
            inv = ((254 - e) << 23).to(tl.float32, bitcast=True)
            q = tl.minimum(tl.maximum(xq * inv[:, None], -448.0), 448.0).to(tl.float8e4nv).to(tl.float32) * s[:, None]
            out_base = out_ptr + g * out_stride_group + pid_token * out_stride_token + head_in_group * HEAD_DIM
            tl.store(out_base + offsets, tl.reshape(q, (HEAD_DIM,)).to(out_ptr.dtype.element_ty))

        def invrope_actq(o, positions, cos_sin_cache, n_groups, heads_per_group, nope_dim, rope_dim, blk=32, scale_dtype=None):
            """-> (rotated + fp8-rounded o as the [T, G, hpg*D] transposed view of a [G, T, hpg*D] buffer, empty scales)."""
            T, H, D = o.shape
            out_buf = torch.empty((n_groups, T, heads_per_group * D), dtype=o.dtype, device=o.device)
            _thf_invrope_actq[(T, n_groups * heads_per_group)](o, positions, cos_sin_cache, out_buf, heads_per_group, o.stride(0),
                                                                o.stride(1), cos_sin_cache.stride(0), out_buf.stride(0),
                                                                out_buf.stride(1), HEAD_DIM=D, NOPE_DIM=nope_dim,
                                                                HALF_ROPE=rope_dim // 2, BLK=blk, num_warps=1, num_stages=1)
            return out_buf.transpose(0, 1), torch.empty(0, dtype=scale_dtype or torch.float32, device=o.device)

        _THF_NS.update(route_topk=route_topk, prep3=prep3, idx_glue=idx_glue, invrope_actq=invrope_actq)
        return _THF_NS

    _THF_ON = {k: _osF.environ.get(k, "0") == "1" for k in ("DS41_FUSE_ROUTER", "DS41_FUSE_HCPREP", "DS41_FUSE_IDX", "DS41_FUSE_OPROJ")}

    # ---------------------------------------------------------------- DS41_FUSE_ROUTER ----------------------------------------
    if _THF_ON["DS41_FUSE_ROUTER"]:
        try:
            _g = globals()
            if not all(n in _g for n in ("_ds41_router_partial", "_ds41_router_reduce", "_ds41_nsm", "_GL7", "triton_cdiv7")):
                raise RuntimeError("needs DS41_ROUTER_SPLITK=1 (its split-K kernels)")
            for _n in ("DS41_ROUTE_STATS", "DS41_KEEP_SET"):
                if _osF.environ.get(_n):
                    raise RuntimeError(f"{_n} reads/edits router logits at the gate; not combined")
            import inspect as _inspF, torch as _tF, triton as _trF
            from vllm.model_executor.layers.fused_moe.router import fused_topk_bias_router as _ftbm
            from vllm.model_executor.layers.fused_moe.router.dsv4_topk import can_use_dsv4_topk as _cudt
            from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner as _MRF
            from vllm._aiter_ops import rocm_aiter_ops as _aiterF
            _thf_K = _thf_build()
            _THF_CTX = []          # gate of the MoE runner whose _forward_impl is running (eligible runners only)
            _THF_PEND = []         # (logits tensor handed out, partials, S, M, N), consumed by identity in fused_topk_bias
            _thf_seen = set()

            def _thf_flush(ent):
                out, part, S, M, N = ent
                _ds41_router_reduce[(triton_cdiv7(M * N, 1024),)](part, out, S, M * N, BLOCK=1024)

            _thf_gl_prev = _GL7.forward

            def _thf_gl_forward(self, x):
                if _THF_CTX and _THF_CTX[-1] is self:
                    w = self.weight; b = getattr(self, "e_score_correction_bias", None)
                    if (x.dim() == 2 and 0 < x.shape[0] <= 64 and x.dtype == _tF.bfloat16 and w.dtype == _tF.bfloat16
                            and w.is_contiguous() and getattr(self, "bias", None) is None and self.out_dtype == _tF.float32
                            and w.shape[0] in (256, 384) and b is not None and b.dtype == _tF.float32
                            and getattr(self, "tid2eid", None) is None):
                        x = x if x.is_contiguous() else x.contiguous()
                        M, K = x.shape; N = w.shape[0]; BN, BK = 64, 64            # = _ds41_router_gemm's tiling and S rule
                        BM = 16 if M <= 16 else 32 if M <= 32 else 64
                        if not _ds41_nsm[0]:
                            _ds41_nsm[0] = _tF.cuda.get_device_properties(x.device).multi_processor_count
                        nkb = (K + BK - 1) // BK; nb = (N + BN - 1) // BN
                        S = max(1, min(nkb, (2 * _ds41_nsm[0]) // nb))
                        while nkb % S:
                            S -= 1
                        part = _tF.empty((S, M, N), dtype=_tF.float32, device=x.device)
                        _ds41_router_partial[(nb, S)](x, w, part, M, N, K, (nkb // S) * BK, BM=BM, BN=BN, BK=BK)
                        out = _tF.empty((M, N), dtype=_tF.float32, device=x.device)
                        _THF_PEND.append((out, part, S, M, N))
                        return out, None
                return _thf_gl_prev(self, x)

            _GL7.forward = _thf_gl_forward
            _thf_ftb_orig = _ftbm.fused_topk_bias
            _thf_ftb_sig = _inspF.signature(_thf_ftb_orig)

            def _thf_fused_topk_bias(*a, **k):
                if _THF_PEND:
                    try:
                        ba = _thf_ftb_sig.bind(*a, **k); ba.apply_defaults(); A = ba.arguments
                    except TypeError:
                        A = None
                    go = A["gating_output"] if A is not None else k.get("gating_output", a[1] if len(a) > 1 else None)
                    ent = next((e for e in _THF_PEND if e[0] is go), None)
                    if ent is not None:
                        _THF_PEND.remove(ent)
                        if A is None:
                            _thf_flush(ent)
                            return _thf_ftb_orig(*a, **k)
                        idt = _tF.int32 if A.get("indices_type") is None else A["indices_type"]
                        bias = A["e_score_correction_bias"]
                        extra = {n: v for n, v in A.items() if n not in (
                            "hidden_states", "gating_output", "scoring_func", "e_score_correction_bias", "topk", "renormalize",
                            "indices_type", "input_tokens", "hash_indices_table", "routed_scaling_factor", "bias_vl", "image_sentinel_lo")}
                        if (not _aiterF.is_fused_moe_enabled() and A["scoring_func"] == "sqrtsoftplus"
                                and A.get("hash_indices_table") is None and not any(v is not None for v in extra.values())
                                and A["hidden_states"].size(0) == go.size(0)
                                and _cudt(go, bias, A["topk"], A["renormalize"], idt)):
                            if len(_thf_seen) < 4 and (go.shape[0], go.shape[1]) not in _thf_seen:
                                _thf_seen.add((go.shape[0], go.shape[1]))
                                _thf_log(f"DS41_FUSE_ROUTER: fused split-K reduce + dsv4_topk ({go.shape[0]}x{go.shape[1]}, S={ent[2]})")
                            return _thf_K["route_topk"](ent[1], go, bias, idt, A["routed_scaling_factor"], input_ids=A.get("input_tokens"),
                                                        bias_vl=A.get("bias_vl"), image_sentinel_lo=A.get("image_sentinel_lo") or 0)
                        _thf_flush(ent)
                return _thf_ftb_orig(*a, **k)

            _ftbm.fused_topk_bias = _thf_fused_topk_bias
            _thf_fi_orig = _MRF._forward_impl

            def _thf_eligible_runner(r):
                try:
                    rt = r.router
                    return (type(rt).__name__ == "FusedTopKBiasRouter" and rt.scoring_func == "sqrtsoftplus"
                            and getattr(rt, "_hash_indices_table", None) is None and rt.e_score_correction_bias is not None
                            and r.gate is not None and not getattr(r, "_fse_fuse_gate", False) and not r.do_naive_dispatch_combine
                            and getattr(r.moe_config, "pcp_size", 1) <= 1 and not r.routed_experts.quant_method.is_monolithic)
                except Exception:
                    return False

            def _thf_forward_impl(self, *a, **k):
                el = getattr(self, "_thf_el", None)
                if el is None:
                    el = self._thf_el = _thf_eligible_runner(self)
                _THF_CTX.append(self.gate if el else None)
                try:
                    return _thf_fi_orig(self, *a, **k)
                finally:
                    _THF_CTX.pop()
                    while _THF_PEND:                 # never expected: logits handed out but not routed through fused_topk_bias
                        _thf_flush(_THF_PEND.pop())

            _MRF._forward_impl = _thf_forward_impl
            _thf_log("DS41_FUSE_ROUTER: router split-K reduce folded into dsv4_topk (one launch per MoE layer)")
        except Exception as _eF1:
            _thf_log(f"DS41_FUSE_ROUTER hook not installed: {_eF1!r}")

    # ---------------------------------------------------------------- DS41_FUSE_HCPREP ----------------------------------------
    if _THF_ON["DS41_FUSE_HCPREP"]:
        try:
            import importlib as _ilF2
            _xF = _ilF2.import_module("vllm_exl3.exl3")
            for _n in ("_ds41_fused_prep2", "_HostExpertCache", "apply_exl3_experts"):
                if not hasattr(_xF, _n):
                    raise RuntimeError(f"EXL3 plugin has no {_n} (needs the patched vllm-exl3 plugin)")
            if not (getattr(_xF, "_EXL3_FUSED_PREP", False) and getattr(_xF, "_EXL3_PREP_IO", False)):
                _thf_log("DS41_FUSE_HCPREP: EXL3_FUSED_PREP/EXL3_PREP_IO off -> prep2 is not used, the fold never triggers")
            _thf_K2 = _thf_build()
            _THF_HC = [None]       # deferred host-cache count: (ids, cache, layer)
            _thf_count_orig = _xF._HostExpertCache.count
            _thf_prep2_orig = _xF._ds41_fused_prep2
            _thf_apply_orig = _xF.apply_exl3_experts
            _thf_k2_n = [0]

            def _thf_hc_flush():
                ent = _THF_HC[0]; _THF_HC[0] = None
                if ent is not None:
                    _thf_count_orig(ent[1], ent[2], ent[0])

            def _thf_hc_count(self, layer, ids):
                if getattr(layer, "_exl3_hc_row", None) is None:
                    return
                if _THF_HC[0] is not None:
                    _thf_hc_flush()
                _THF_HC[0] = (ids, self, layer)

            def _thf_prep2(ids, weights, n_exp, cold_mask, x2d):
                ent = _THF_HC[0]; acc = None
                if ent is not None and ent[0] is ids:
                    li = ent[2]._exl3_hc_row
                    if ent[1].layers[li]["n"] == n_exp and n_exp + 1 <= ent[1].acc.shape[1]:
                        acc = ent[1].acc[li]
                r = _thf_K2["prep3"](ids, weights, n_exp, cold_mask, x2d, acc)
                if r is None:
                    return _thf_prep2_orig(ids, weights, n_exp, cold_mask, x2d)
                if acc is not None:
                    _THF_HC[0] = None
                if _thf_k2_n[0] < 2:
                    _thf_k2_n[0] += 1
                    _thf_log(f"DS41_FUSE_HCPREP: prep + host-cache count in one launch (pairs {ids.numel()}, count folded {acc is not None})")
                return r

            def _thf_apply(*a, **k):
                try:
                    return _thf_apply_orig(*a, **k)
                finally:
                    if _THF_HC[0] is not None:   # prep2 not reached (fallback paths): count as before
                        _thf_hc_flush()

            _xF._HostExpertCache.count = _thf_hc_count
            _xF._ds41_fused_prep2 = _thf_prep2
            _xF.apply_exl3_experts = _thf_apply
            _thf_log("DS41_FUSE_HCPREP: host-cache hotness count folded into the EXL3 fused routing prep")
        except Exception as _eF2:
            _thf_log(f"DS41_FUSE_HCPREP hook not installed: {_eF2!r}")

    # ---------------------------------------------------------------- DS41_FUSE_IDX -------------------------------------------
    if _THF_ON["DS41_FUSE_IDX"]:
        try:
            import torch as _tF3
            from vllm.models.deepseek_v41.nvidia import flashinfer_sparse as _fsF
            _ACF = _fsF.DeepseekV4FlashInferSM120Attention
            _thf_fd_orig = _ACF._forward_decode
            _thf_K3 = _thf_build()
            _thf_k3_n = [0]

            def _thf_forward_decode(self, q, kv_cache, swa_metadata, attn_metadata, swa_only, output):
                T = swa_metadata.num_decode_tokens
                swa_indices = swa_metadata.decode_swa_indices
                swa_lens = swa_metadata.decode_swa_lens
                ok = (getattr(_fsF, "_DS41_PAD_FIX", False) and 0 < T <= 64 and swa_indices is not None and swa_lens is not None
                      and swa_indices.dtype == _tF3.int32 and swa_indices.is_contiguous()
                      and swa_indices.numel() == T * swa_indices.shape[-1])
                if ok and not swa_only:
                    tb = self.topk_indices_buffer
                    ok = (attn_metadata is not None and swa_metadata.is_valid_token is not None and tb is not None
                          and swa_metadata.token_to_req_indices is not None and tb.dtype == _tF3.int32 and tb.stride(-1) == 1
                          and attn_metadata.block_table.dtype == _tF3.int32 and attn_metadata.block_table.stride(-1) == 1
                          and swa_metadata.token_to_req_indices.dtype == _tF3.int32
                          and swa_metadata.is_valid_token.dtype == _tF3.bool)
                if not ok:
                    return _thf_fd_orig(self, q, kv_cache, swa_metadata, attn_metadata, swa_only, output)
                num_decodes = swa_metadata.num_decodes
                if swa_only:
                    swa_fixed, extra_sparse_indices, extra_sparse_lengths = _thf_K3["idx_glue"](swa_indices)
                else:
                    swa_fixed, extra_sparse_indices, extra_sparse_lengths = _thf_K3["idx_glue"](
                        swa_indices, self.topk_indices_buffer[:T], swa_metadata.token_to_req_indices,
                        attn_metadata.block_table[:num_decodes], attn_metadata.block_size // self.compress_ratio,
                        swa_metadata.is_valid_token[:T])
                if _thf_k3_n[0] < 2:
                    _thf_k3_n[0] += 1
                    _thf_log(f"DS41_FUSE_IDX: decode index glue in one launch (tokens {T}, swa_only {swa_only})")
                # ---- rest = upstream _forward_decode after its index preparation ----
                q = self._prepare_query(q, output)
                swa_cache = self._as_sparse_cache(self.swa_cache_layer.kv_cache)
                extra_cache = self._as_sparse_cache(kv_cache) if kv_cache is not None else None
                if extra_cache is not None and extra_sparse_indices is None:
                    raise RuntimeError("Compressed sparse MLA decode requires compressed sparse indices.")
                _fsF.flashinfer_trtllm_batch_decode_sparse_mla_dsv4(
                    query=q,
                    swa_kv_cache=swa_cache,
                    workspace_buffer=self._get_workspace(q.device),
                    sparse_indices=swa_fixed,
                    compressed_kv_cache=extra_cache,
                    out=output,
                    bmm1_scale=self.scale,
                    sinks=self.attn_sink,
                    kv_layout="NHD",
                    swa_topk_lens=swa_lens,
                    extra_sparse_indices=extra_sparse_indices,
                    extra_sparse_topk_lens=extra_sparse_lengths,
                )

            _ACF._forward_decode = _thf_forward_decode
            _thf_log("DS41_FUSE_IDX: sparse-MLA decode global top-k + pad fix fused (one launch per layer)")
        except Exception as _eF3:
            _thf_log(f"DS41_FUSE_IDX hook not installed: {_eF3!r}")

    # ---------------------------------------------------------------- DS41_FUSE_OPROJ -----------------------------------------
    if _THF_ON["DS41_FUSE_OPROJ"]:
        try:
            _g = globals()
            if not ("_ds41_firq" in _g and "_origA" in _g and _g.get("_blkA") == 32
                    and _osF.environ.get("DS41_WOA_ACTQ_TRITON", "0") == "1"):
                raise RuntimeError("needs DS41_WOA_ACTQ=32 DS41_WOA_ACTQ_TRITON=1 (fuses that exact rounding rule)")
            import importlib as _ilF, inspect as _inspF4, torch as _tF4
            _thf_K4 = _thf_build()
            _thf_firq_prev = _ds41_firq
            _thf_firq_sig = _inspF4.signature(_origA)
            _thf_k4_n = [0]

            def _thf_firq(o, *a, **k):
                if (not k.get("quantize", True) and not (_offA and _osA.path.exists(_offA)) and isinstance(o, _tF4.Tensor)
                        and o.dim() == 3 and 0 < o.shape[0] <= 64 and o.dtype == _tF4.bfloat16 and o.stride(-1) == 1):
                    A = _thf_firq_sig.bind(o, *a, **k); A.apply_defaults(); A = A.arguments
                    cs, pos = A["cos_sin_cache"], A["positions"]
                    D = o.shape[2]; nope, rope = int(A["nope_dim"]), int(A["rope_dim"])
                    if (D == nope + rope and D % 32 == 0 and rope % 2 == 0 and cs.dtype == _tF4.float32 and cs.shape[-1] == rope
                            and pos.dtype == _tF4.int64 and o.shape[1] == A["n_groups"] * A["heads_per_group"]):
                        if _thf_k4_n[0] < 2:
                            _thf_k4_n[0] += 1
                            _thf_log(f"DS41_FUSE_OPROJ: inverse RoPE + fp8 round trip in one launch (o {tuple(o.shape)})")
                        return _thf_K4["invrope_actq"](o, pos, cs, int(A["n_groups"]), int(A["heads_per_group"]), nope, rope,
                                                       scale_dtype=_tF4.int32 if A["tma_aligned_scales"] else _tF4.float32)
                return _thf_firq_prev(o, *a, **k)

            _thf_n4 = 0
            for _mn in ("vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant", "vllm.models.deepseek_v4.nvidia.ops.o_proj",
                        "vllm.models.deepseek_v41.nvidia.ops.o_proj", "vllm.models.deepseek_v41.nvidia.dspark",
                        "vllm.models.deepseek_v41.attention", "vllm.models.deepseek_v4.attention"):
                try:
                    _m = _ilF.import_module(_mn)
                except Exception:
                    continue
                if getattr(_m, "fused_inv_rope_fp8_quant", None) is _thf_firq_prev:
                    _m.fused_inv_rope_fp8_quant = _thf_firq; _thf_n4 += 1
            _thf_log(f"DS41_FUSE_OPROJ: inverse RoPE + DS41_WOA_ACTQ fused, no contiguous copy ({_thf_n4} sites)")
        except Exception as _eF4:
            _thf_log(f"DS41_FUSE_OPROJ hook not installed: {_eF4!r}")
except Exception as _eF:
    print(f"[sitecustomize] fusion hooks failed: {_eF!r}", flush=True)

# ---- DS41_CAR block appended (custom all-reduce hooks) ----

# ======================================================================================================================
# DS41_CAR (car_hook.py, 2026-10-19): vLLM custom all-reduce (CA) inside the decode CUDA graphs on the tested host.
# make-sitecustomize.sh appends this block to a base sitecustomize. Inert unless DS41_CAR=1.
#
# Root cause of the boot crash "Failed: Cuda error csrc/custom_all_reduce.cuh:164 'invalid argument'"
# (= CUDACHECK(cudaIpcGetMemHandle(...)) in CustomAllreduce::get_graph_buffer_ipc_meta, printed right after
# "Capturing CUDA graphs (FULL) 6/6"): exllamav3/__init__.py (1.4.9, imported by the vllm_exl3 plugin) calls
# torch._C._accelerator_setAllocatorSettings("expandable_segments:True") whenever PYTORCH_CUDA_ALLOC_CONF is unset, and
# serve/serve.sh leaves it unset exactly when NO_CUSTOM_AR is empty. Every all-reduce input recorded during graph
# capture then lives in a VMM (cuMemCreate) segment of the graph pool, which cudaIpcGetMemHandle rejects. CA's own IPC
# buffers are plain cudaMalloc (allocate_shared_buffer_and_handle), so CA init and eager prefill work; only the
# graph-buffer registration at the end of the capture window dies (exit() inside CUDACHECK, hence no Python traceback).
#
# Knobs (DS41_* reach the container through serve/serve.sh PASS_ENV):
#   DS41_CAR_TOGGLE=1 (default)  expandable_segments:False only inside CustomAllreduce.capture() (the window whose buffers
#                     get IPC-registered), restored right after the registration. The graph pool gets cudaMalloc segments
#                     -> zero-copy registered CA in the graphs; weights, KV and eager prefill keep expandable segments.
#   (always on)       during capture, a CA input that is not cudaIpcGetMemHandle-capable (cuPointerGetAttribute
#                     IS_LEGACY_CUDA_IPC_CAPABLE) takes CA's copy path (memcpy into the pre-registered IPC buffer) instead
#                     of crashing the registration; counted and logged per capture window ("[car] ..." lines).
#   DS41_CAR_COPY=1   copy path for every captured CA call (no graph-buffer registration at all; one D2D memcpy node per
#                     all-reduce). With DS41_CAR_TOGGLE=0 every input is non-capable anyway -> same result plus diagnostics.
#   DS41_CAR_MAX_KB=n CA only for inputs < n KiB (larger ones fall through to NCCL); default = vLLM's 8 MiB cap.
#   DS41_CAR_PCIE_IPC=1  set VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 (FlashInfer PCIe IPC all-reduce for inputs up to the
#                     largest capture size; dispatched before CA) and log its setup.
#   DS41_CAR_ALGO=1stage|2stage  -> VLLM_CUSTOM_ALLREDUCE_ALGO (vLLM default at TP2: 1stage).
#   DS41_CAR_DIAG=n   details for the first n non-capable inputs / fall-through shapes per window (default 4).
# Per capture window the log gets: the dispatch census of every captured TP all-reduce (pcie_ipc / custom / nccl) and,
# for CA, zero-copy vs copy-path counts and the allocator state before/inside the window.
# ======================================================================================================================
try:
    import os as _osK
    if _osK.environ.get("DS41_CAR", "0") == "1":
        if _osK.environ.get("DS41_CAR_PCIE_IPC", "0") == "1":
            _osK.environ.setdefault("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", "1")
        if _osK.environ.get("DS41_CAR_ALGO"):
            _osK.environ.setdefault("VLLM_CUSTOM_ALLREDUCE_ALGO", _osK.environ["DS41_CAR_ALGO"])
        import contextlib as _clK, ctypes as _ctK, sys as _sysK, traceback as _tbK
        import torch as _tK
        from vllm.device_allocator import alloc_conf as _acK
        from vllm.distributed import parallel_state as _psK
        from vllm.distributed.device_communicators import cuda_communicator as _ccK
        from vllm.distributed.device_communicators import custom_all_reduce as _carK

        _CAK = _carK.CustomAllreduce
        _K_TOGGLE = _osK.environ.get("DS41_CAR_TOGGLE", "1") == "1"
        _K_COPY = _osK.environ.get("DS41_CAR_COPY", "0") == "1"
        _K_MAXB = int(float(_osK.environ.get("DS41_CAR_MAX_KB", "0") or 0) * 1024)
        _K_DIAG = int(_osK.environ.get("DS41_CAR_DIAG", "4") or 0)
        _K_ES = _acK.EXPANDABLE_SEGMENTS
        _K_CU = []

        def _k_log(msg):
            print(f"[car pid={_osK.getpid()}] {msg}", file=_sysK.stderr, flush=True)

        def _k_attr(ptr, attr):
            """cuPointerGetAttribute -> int, or None if the driver rejects the pointer."""
            if not _K_CU:
                f = _ctK.CDLL("libcuda.so.1").cuPointerGetAttribute
                f.argtypes = [_ctK.POINTER(_ctK.c_uint64), _ctK.c_int, _ctK.c_uint64]
                f.restype = _ctK.c_int
                _K_CU.append(f)
            v = _ctK.c_uint64(0)   # 8 zeroed bytes: booleans/ints are written into the low half
            return v.value if _K_CU[0](_ctK.byref(v), attr, ptr) == 0 else None

        def _k_ipc_capable(ptr):
            try:
                return _k_attr(ptr, 10) == 1   # CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE
            except Exception as e:             # no libcuda symbol etc. -> treat as not capable (copy path is always safe)
                if not _K_CU:
                    _K_CU.append(lambda *a: 1)
                    _k_log(f"cuPointerGetAttribute unavailable ({e!r}); every captured CA call takes the copy path")
                return False

        def _k_ptr_info(ptr):
            # 2 MEMORY_TYPE (1 host, 2 device, 4 unified), 10 IS_LEGACY_CUDA_IPC_CAPABLE, 11 RANGE_START_ADDR,
            # 12 RANGE_SIZE, 17 MEMPOOL_HANDLE
            t, ipc, rs, rz, mp = (_k_attr(ptr, a) for a in (2, 10, 11, 12, 17))
            return (f"memtype={t} ipc_capable={ipc} range_start=0x{(rs or 0):x} offset={ptr - (rs or ptr)} "
                    f"range_size={(rz or 0) / 2**20:.1f}MiB mempool={'0x%x' % mp if mp else 0}")

        def _k_stack():
            fr = [f for f in _tbK.extract_stack()[:-3]
                  if not any(s in f.filename for s in ("/torch/", "contextlib", "/distributed/", "sitecustomize"))]
            return " <- ".join(f"{'/'.join(f.filename.split('/')[-2:])}:{f.lineno}:{f.name}" for f in reversed(fr[-5:]))

        def _k_conf():
            g = getattr(_tK._C, "_accelerator_getAllocatorSettings", None)
            if g is not None:
                try:
                    return g() or ""
                except Exception:
                    pass
            return _acK.current_alloc_conf()

        def _k_es_live():
            v = _acK.expandable_segments_enabled()          # live torch state; None if unreadable
            return _acK.conf_flag_enabled(_k_conf(), _K_ES) if v is None else bool(v)

        def _k_st(self):
            st = self.__dict__.get("_ds41_car_st")
            if st is None:
                st = self.__dict__["_ds41_car_st"] = {"win": 0}
            return st

        # --- CA: per-call IPC check during capture; non-capable inputs -> copy path ----------------------------------
        _k_orig_ar = _CAK.all_reduce

        def _ds41_car_all_reduce(self, inp, *, out=None, registered=False):
            if registered and _tK.cuda.is_current_stream_capturing():
                st = _k_st(self)
                st["n"] = st.get("n", 0) + 1
                st["bmax"] = max(st.get("bmax", 0), inp.numel() * inp.element_size())
                if _K_COPY:
                    registered = False
                elif not _k_ipc_capable(inp.data_ptr()):
                    registered = False
                    st["bad"] = st.get("bad", 0) + 1
                    if st["bad"] <= _K_DIAG:
                        _k_log(f"window {st['win']}: CA input not IPC-capable -> copy path: shape={tuple(inp.shape)} "
                               f"{inp.dtype} {_k_ptr_info(inp.data_ptr())} | {_k_stack()}")
                st["reg" if registered else "copy"] = st.get("reg" if registered else "copy", 0) + 1
            return _k_orig_ar(self, inp, out=out, registered=registered)

        _CAK.all_reduce = _ds41_car_all_reduce

        # --- CA: allocator toggle around the capture window ----------------------------------------------------------
        _k_orig_capture = _CAK.capture

        @_clK.contextmanager
        def _ds41_car_capture(self):
            st = _k_st(self)
            st.update(n=0, reg=0, copy=0, bad=0, bmax=0)
            st["win"] += 1
            restore = None
            live = _k_es_live() if not self.disabled else None
            if _K_TOGGLE and live:
                try:
                    conf = _k_conf()
                    restore = conf if _acK.conf_flag_enabled(conf, _K_ES) else _acK.with_conf_flag(conf, _K_ES, True)
                    _acK.set_alloc_conf(_acK.with_conf_flag(conf, _K_ES, False))
                except Exception as e:   # no toggle -> non-capable inputs take the copy path below, still no crash
                    _k_log(f"window {st['win']}: allocator toggle failed ({e!r}); continuing without it")
                    restore = None
            st["es"] = (live, _k_es_live() if live is not None else None)
            try:
                with _k_orig_capture(self):
                    yield
            finally:
                if restore is not None:
                    _acK.set_alloc_conf(restore)
                    _k_log(f"window {st['win']}: allocator restored to '{restore}' (expandable_segments live: "
                           f"{_k_es_live()})")

        _CAK.capture = _ds41_car_capture

        _k_orig_reg = _CAK.register_graph_buffers

        def _ds41_car_register(self):
            st = _k_st(self)
            _k_log(f"window {st.get('win')}: {st.get('n', 0)} captured CA all-reduces -> {st.get('reg', 0)} zero-copy "
                   f"(IPC-registered), {st.get('copy', 0)} copy path ({st.get('bad', 0)} not IPC-capable), max "
                   f"{st.get('bmax', 0) / 1024:.0f} KiB; expandable_segments before/inside window {st.get('es')}; "
                   f"registering now")
            return _k_orig_reg(self)

        _CAK.register_graph_buffers = _ds41_car_register

        if _K_MAXB > 0:
            _k_orig_should = _CAK.should_custom_ar

            def _ds41_car_should(self, inp):
                if inp.numel() * inp.element_size() >= _K_MAXB:
                    return False
                return _k_orig_should(self, inp)

            _CAK.should_custom_ar = _ds41_car_should

        # --- dispatch census of the TP all-reduces recorded in each capture window ------------------------------------
        _CCK = _ccK.CudaCommunicator
        _k_orig_cc_ar = _CCK.all_reduce

        def _ds41_car_cc_all_reduce(self, input_):
            cen = self.__dict__.get("_ds41_car_census")
            if cen is not None and _tK.cuda.is_current_stream_capturing():
                try:
                    pc, ca = self.fi_pcie_ipc_ar_comm, self.ca_comm
                    if pc is not None and pc.should_use(input_):
                        k = "pcie_ipc"
                    elif ca is not None and not ca.disabled and ca.should_custom_ar(input_):
                        k = "custom"
                    else:
                        k = "nccl/other"
                        s = (tuple(input_.shape), str(input_.dtype))
                        if s not in cen.setdefault("_fall", []) and len(cen["_fall"]) < _K_DIAG:
                            cen["_fall"].append(s)
                    cen[k] = cen.get(k, 0) + 1
                except Exception as e:
                    cen["census_error"] = repr(e)
            return _k_orig_cc_ar(self, input_)

        _CCK.all_reduce = _ds41_car_cc_all_reduce

        _k_orig_cc_init = _CCK.__init__

        def _ds41_car_cc_init(self, *a, **k):
            _k_orig_cc_init(self, *a, **k)
            if getattr(self, "world_size", 1) <= 1:
                return
            ca, pc = getattr(self, "ca_comm", None), getattr(self, "fi_pcie_ipc_ar_comm", None)
            try:
                _k_log(f"{getattr(self, 'unique_name', '?')}: custom AR "
                       f"{'none' if ca is None else ('disabled' if ca.disabled else 'enabled, max %d KiB, registered capture=%s' % (ca.max_size // 1024, ca._capture_registered))}"
                       f"; FlashInfer PCIe IPC {'none' if pc is None else ('disabled' if pc.disabled else 'pending setup')}"
                       f"; allocator '{_k_conf()}' expandable_segments live={_k_es_live()}")
            except Exception as e:
                _k_log(f"communicator status log failed: {e!r}")
            if pc is not None and not getattr(type(pc), "_ds41_car_patched", False):
                cls = type(pc)
                cls._ds41_car_patched = True
                _k_orig_setup = cls.setup

                def _ds41_car_pc_setup(pself, **kw):
                    r = _k_orig_setup(pself, **kw)
                    _k_log(f"FlashInfer PCIe IPC setup: workspace {'READY' if pself.workspace is not None else 'NONE'}"
                           f", disabled={pself.disabled}, hidden={pself.hidden_dim}, dtype={pself.dtype}, "
                           f"capture sizes {list(kw.get('capture_sizes') or [])}")
                    return r

                cls.setup = _ds41_car_pc_setup

        _CCK.__init__ = _ds41_car_cc_init

        _k_orig_gc = _psK.GroupCoordinator.graph_capture

        @_clK.contextmanager
        def _ds41_car_graph_capture(self, graph_capture_context=None):
            dc = self.device_communicator
            track = isinstance(dc, _CCK) and getattr(dc, "world_size", 1) > 1
            if track:
                dc.__dict__["_ds41_car_census"] = {}
                pc = dc.fi_pcie_ipc_ar_comm
                if pc is not None and not pc.disabled and pc.workspace is None:
                    _k_log(f"{self.unique_name}: FlashInfer PCIe IPC requested but its workspace was never set up "
                           f"(warmup_flashinfer_pcie_ipc_allreduce did not run) -> every all-reduce falls through")
            cm = _k_orig_gc(self, graph_capture_context)
            ctx = cm.__enter__()
            try:
                yield ctx
            except BaseException:
                if track:
                    dc.__dict__.pop("_ds41_car_census", None)
                if not cm.__exit__(*_sysK.exc_info()):
                    raise
            else:
                if track:
                    cen = dc.__dict__.pop("_ds41_car_census", {})
                    fall = cen.pop("_fall", [])
                    _k_log(f"{self.unique_name} graph-capture window: captured all-reduce dispatch {cen}"
                           + (f"; nccl/other shapes {fall}" if fall else ""))
                cm.__exit__(None, None, None)

        _psK.GroupCoordinator.graph_capture = _ds41_car_graph_capture

        # --- FlashInfer PCIe IPC: its workspace is allocated + tuned in kernel_warmup(), which the base sitecustomize
        # replaces with a no-op (DeepGEMM / sparse-MLA warmup asserts) -> without this the backend is listed in
        # "Using ['FLASHINFER_PCIE_IPC', ...]" but never set up, and every all-reduce falls through to NCCL (09-30 arpcie).
        if _osK.environ.get("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", "0") == "1":
            from vllm.v1.worker import gpu_worker as _gwK
            _k_orig_cw = _gwK.Worker.compile_or_warm_up_model

            def _ds41_car_compile_or_warm_up(self, *a, **k):
                from vllm.distributed.device_communicators import flashinfer_pcie_ipc_all_reduce as _fpK
                _k_log("running warmup_flashinfer_pcie_ipc_allreduce before capture (kernel_warmup is "
                       f"{getattr(_gwK.kernel_warmup, '__name__', '?')} here)")
                try:
                    _fpK.warmup_flashinfer_pcie_ipc_allreduce(self)
                except Exception as e:
                    _k_log(f"FlashInfer PCIe IPC warmup failed: {e!r}")
                    raise
                return _k_orig_cw(self, *a, **k)

            _gwK.Worker.compile_or_warm_up_model = _ds41_car_compile_or_warm_up

        print(f"[sitecustomize] DS41_CAR: custom all-reduce hooks (toggle={int(_K_TOGGLE)}, copy={int(_K_COPY)}, "
              f"max_kb={_K_MAXB // 1024 or 'vllm'}, pcie_ipc={_osK.environ.get('VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC', '0')}, "
              f"algo={_osK.environ.get('VLLM_CUSTOM_ALLREDUCE_ALGO', 'vllm')})", file=_sysK.stderr)
except Exception as _eK:
    import sys as _sysK2
    print(f"[sitecustomize] DS41_CAR hook failed: {_eK!r}", file=_sysK2.stderr)

# ---- DS41_FP8AR block appended (8-bit prefill all-reduce; inert unless DS41_FP8AR=1) ----
# ======================================================================================================================
# DS41_FP8AR (2026-10-20): 8-bit compressed one-shot all-reduce for the TP=2 PREFILL all-reduces
# (hand-PTX kernel kernels/fp8ar/fp8ar_kernels.cu, runtime kernels/fp8ar/fp8ar_runtime.py), appended to this sitecustomize
# last. Inert unless DS41_FP8AR=1; needs the recipe at /opt/recipe and kernels/build/fp8ar_ext (kernels/build.sh).
# Eager bf16 TP all-reduces with >= DS41_FP8AR_MIN_TOKENS (256) rows -> each rank pushes its partial as int8 (default; e4m3/e5m2/
# bf16 selectable) + per-32 bf16 scales into the peer's cudaMalloc/IPC receive buffer over PCIe P2P; both ranks reduce the same
# bytes -> bit-identical results. Decode (CUDA graphs, FlashInfer PCIe IPC), small eager batches and the embedding all-reduce
# keep the original dispatch. Knobs: see the fp8ar_runtime.py docstring (DS41_FP8AR_FMT/BLK/SCALE/MIN_TOKENS/CHECK/...).
# ======================================================================================================================
try:
    import os as _osP
    if _osP.environ.get("DS41_FP8AR", "0") == "1":
        import sys as _sysP
        _dP = _osP.environ.get("DS41_FP8AR_DIR", "/opt/recipe/kernels/fp8ar")
        if _dP not in _sysP.path:
            _sysP.path.append(_dP)
        import fp8ar_runtime as _fpP
        _fpP.install()
except Exception as _eP:
    import sys as _sysP2
    print(f"[sitecustomize] DS41_FP8AR hook failed: {_eP!r}", file=_sysP2.stderr)

# ===== length-aware indexer top-k (DS41_ROWTOPK=1; serve.sh default on) =====
# vLLM's persistent_topk (the decode top-k on sm_120: cooperative_topk is excluded on the SM12x family) partitions the PADDED logits
# width (= max_model_len, 1M by default) across cooperative CTA groups, so its time tracks max_model_len instead of the actual context lengths.
# torch.ops.rtx8.rowtopk (kernels/rowtopk, exact, deterministic index order, graph-safe) reads only each row's valid prefix.
# Replaces the "persistent" backend of SparseIndexerTopk.forward only; every other backend is untouched.
# DS41_ROWTOPK_SO = the built library (default: kernels/build/rowtopk, built by kernels/build.sh).
try:
    import os as _o14
    if _o14.environ.get("DS41_ROWTOPK", "0") == "1":
        import torch as _t14
        _t14.ops.load_library(_o14.environ.get("DS41_ROWTOPK_SO", "/opt/recipe/kernels/build/rowtopk/rowtopk.so"))
        from vllm.model_executor.layers import indexer_topk as _it14
        _SIT14 = _it14.SparseIndexerTopk
        _fw14 = _SIT14.forward
        _n14 = [0]

        def _ds41_rowtopk_forward(self, logits, seq_lens, next_n, topk_indices, topk_tokens, max_seq_len):
            if (topk_tokens in (512, 1024, 2048) and logits.dtype == _t14.float32 and logits.dim() == 2
                    and logits.stride(1) == 1 and self.resolve_backend(logits, topk_tokens, logits.shape[0]) == "persistent"):
                rows = logits.shape[0]
                lens = seq_lens.reshape(-1) if seq_lens.numel() == rows else _SIT14._row_ends(seq_lens, next_n, rows)
                if lens.dtype != _t14.int32:
                    lens = lens.to(_t14.int32)
                _t14.ops.rtx8.rowtopk(logits, lens.contiguous(), topk_indices, topk_tokens)
                if _n14[0] == 0:
                    print(f"[ds41] rowtopk replaces persistent_topk (first call: rows {rows}, width {logits.shape[1]}, k {topk_tokens})", flush=True)
                _n14[0] += 1
                return None
            return _fw14(self, logits, seq_lens, next_n, topk_indices, topk_tokens, max_seq_len)

        _SIT14.forward = _ds41_rowtopk_forward
        print("[ds41] DS41_ROWTOPK hook installed", flush=True)
except Exception as _e14:
    print(f"[ds41] rowtopk hook not installed: {_e14!r}", flush=True)

# ===== length-bounded decode candidate mask (with DS41_ROWTOPK=1; DS41_MASK_BOUNDED=0 turns only this part off) =====
# apply_candidate_mask writes -inf over the whole PADDED logits width (= max_model_len) of every decode row (rows x 1M x 4 B per call).
# With rowtopk only [0, len) of each row is ever read, so the decode path (row_ks None) only masks columns < row end: identical values
# where they are consumed, work proportional to the actual context. Prefill (row_ks given) keeps the original kernel.
try:
    import os as _o15
    if (_o15.environ.get("DS41_ROWTOPK", "0") == "1"
            and _o15.environ.get("DS41_MASK_BOUNDED", "1") == "1"):
        import torch as _t15
        from vllm.triton_utils import tl as _tl15, triton as _tr15
        from vllm.model_executor.layers import sparse_attn_indexer as _sai15
        from vllm.model_executor.kernels.attention.dsa import candidate_blocks as _cb15

        @_tr15.jit(do_not_specialize=["width", "nblocks"])
        def _ds41_mask_bounded_kernel(logits, ends, flags, stride_row, stride_col, stride_end, width, nblocks,
                                      BLOCK_SIZE: _tl15.constexpr, ROW_REPEAT: _tl15.constexpr, TILE: _tl15.constexpr,
                                      NPROG: _tl15.constexpr):
            row = _tl15.program_id(0).to(_tl15.int64)
            pid = _tl15.program_id(1)
            end = _tl15.load(ends + row // ROW_REPEAT * stride_end)
            end = _tl15.minimum(end, width)
            edge = _tl15.load(flags + row * (nblocks + 1) + nblocks)
            for t in range(pid, _tl15.cdiv(end, TILE), NPROG):
                cols = t * TILE + _tl15.arange(0, TILE)
                valid = cols < end
                keep = _tl15.load(flags + row * (nblocks + 1) + cols // BLOCK_SIZE, valid, other=0)
                keep = (keep != 0) | ((cols == width - 1) & (edge != 0))
                _tl15.store(logits + row * stride_row + cols * stride_col, -float("inf"), valid & ~keep)

        _acm15 = _sai15._apply_candidate_mask
        _n15 = [0]

        def _ds41_apply_candidate_mask(logits, row_ks, row_ke, candidate_blocks, block_size, row_repeat=1):
            if row_ks is not None or not logits.is_cuda:
                return _acm15(logits, row_ks, row_ke, candidate_blocks, block_size, row_repeat)
            rows, width = logits.shape
            if not rows or not width:
                return
            nblocks = _tr15.cdiv(width, block_size)
            flags = _t15.empty((rows, nblocks + 1), device=logits.device, dtype=_t15.uint8)
            _cb15._candidate_flags_kernel[(rows,)](candidate_blocks, None, flags, *candidate_blocks.stride(), 0, width, nblocks,
                                                  block_size, candidate_blocks.shape[1], False, row_repeat)
            _ds41_mask_bounded_kernel[(rows, 8)](logits, row_ke, flags, *logits.stride(), row_ke.stride(0), width, nblocks,
                                                 block_size, row_repeat, 1024, 8)
            if _n15[0] == 0:
                print(f"[ds41] bounded candidate mask (first call: rows {rows}, width {width}, block {block_size}, repeat {row_repeat})", flush=True)
            _n15[0] += 1

        _sai15._apply_candidate_mask = _ds41_apply_candidate_mask
        print("[ds41] length-bounded decode candidate mask installed", flush=True)
except Exception as _e15:
    print(f"[ds41] bounded candidate mask not installed: {_e15!r}", flush=True)

# =====================================================================================================================
# 8x profile hooks (serve/serve.sh PROFILE=8x: one TP4 + EP4 replica per 4 GPUs of an 8-GPU PCIe node). Each one is off
# unless its variable is set (serve/profile-8x.env sets them), except the expert-parallel geometry fix, which only acts under
# --enable-expert-parallel. Module directories default to the recipe mounted at /opt/recipe.
# =====================================================================================================================

# ===== rtx8 (2026-10-21): expert parallel for the EXL3 routed experts (8x RTX PRO 6000 throughput mode) =====
# Under --enable-expert-parallel the MoE layer is not TP-sharded (moe tp_size 1: each rank holds WHOLE local experts), but
# vllm_exl3's _resolve_tp_geometry() falls back to the process-wide TP size because RoutedExperts exposes tp_size only via
# moe_config. Record the MoE TP geometry on the layer so the loader keeps whole experts. No effect without EP.
try:
    import vllm_exl3.exl3 as _x8
    _cw8_orig = _x8.Exl3MoEMethod.create_weights

    def _cw8(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **kw):
        try:
            mpc = self.moe.moe_parallel_config
            if getattr(mpc, "use_ep", False):
                layer._exl3_tp_size = int(mpc.tp_size)
                if not getattr(_x8, "_rtx8_ep_logged", False):
                    _x8._rtx8_ep_logged = True
                    print(f"[rtx8] EXL3 MoE expert parallel: ep_size={mpc.ep_size} ep_rank={mpc.ep_rank} moe_tp={mpc.tp_size} "
                          f"local_experts={num_experts} intermediate={intermediate_size_per_partition}", flush=True)
        except Exception as _e8:
            print(f"[rtx8] EP hook: {_e8!r}", flush=True)
        return _cw8_orig(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **kw)

    _x8.Exl3MoEMethod.create_weights = _cw8
except Exception as _e8:
    print(f"[rtx8] EP hook not installed: {_e8!r}")

# ===== rtx8: 8-bit all-reduce for TP4 prefill and decode (DS41_AR8_TP4=1; module kernels/ar8tp4, DS41_AR8_DIR) =====
try:
    import os as _o8
    if _o8.environ.get("DS41_AR8_TP4", "0") == "1":
        import sys as _s8
        _d8 = _o8.environ.get("DS41_AR8_DIR", "/opt/recipe/kernels/ar8tp4")
        if _d8 not in _s8.path:
            _s8.path.insert(0, _d8)
        import ar8_tp4 as _ar8
        _ar8.install()
except Exception as _e8b:
    print(f"[rtx8] ar8_tp4 not installed: {_e8b!r}", flush=True)

# ===== rtx8: FlashInfer PCIe-IPC all-reduce only up to DS41_IPC_MAX_ROWS rows (larger decode batches -> NCCL) =====
# At TP4 on PCIe the PCIe-IPC ring kernel is slower than NCCL for >~64-row decode batches (26% of a c64 verify step), while it
# beats NCCL's ~20-50 us latency for small ones. With DS41_CAR=1 + DS41_IPC_MAX_ROWS=64 both regimes get the faster backend.
try:
    import os as _o9
    _ipc_max = int(_o9.environ.get("DS41_IPC_MAX_ROWS", "0") or 0)
    if _ipc_max > 0:
        from vllm.distributed.device_communicators import flashinfer_pcie_ipc_all_reduce as _fpi
        _su9 = _fpi.FlashInferPcieIpcAllReduce.should_use

        def _su9_capped(self, inp):
            return inp.dim() == 2 and inp.shape[0] <= _ipc_max and _su9(self, inp)

        _fpi.FlashInferPcieIpcAllReduce.should_use = _su9_capped
        print(f"[rtx8] FlashInfer PCIe-IPC all-reduce capped at {_ipc_max} rows (larger -> next backend)", flush=True)
except Exception as _e9:
    print(f"[rtx8] IPC cap not installed: {_e9!r}", flush=True)

# ===== rtx8: replicated lm_head (DS41_LMHEAD_REPLICATE=1) =====
# At TP4 the vocab-parallel lm_head forces an all-gather of [rows, vocab] logits every step (target + DSpark drafter). Right before
# CUDA-graph capture every SHARDED ParallelLMHead is all-gathered ONCE into the full vocab (deterministic order on all ranks): if
# the recipe's DS41_FP8_LMHEAD already converted it (that happens on the first eager call, i.e. before capture), its fp8 codes and
# scales in _lm10 are gathered; otherwise the bf16 weight is gathered (and DS41_FP8_LMHEAD converts the full weight afterwards).
# LogitsProcessor._get_logits then skips the gather for these heads. Same logits (rank-order concatenation of the shards).
# v2 (2026-10-21 22:00): v1 only handled the bf16 case, so with DS41_FP8_LMHEAD=1 (the recipe default) it was a silent no-op.
try:
    import os as _o12
    if _o12.environ.get("DS41_LMHEAD_REPLICATE", "0") == "1":
        import gc as _gc12, torch as _t12
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead as _PH12
        from vllm.model_executor.layers import logits_processor as _lp12
        from vllm.v1.worker.gpu import model_runner as _mr12
        _st12 = {"done": False}
        _cap12 = _mr12.GPUModelRunner.capture_model

        def _rtx8_gather_rows(g, t):
            if t.dtype in (_t12.float8_e4m3fn, _t12.float8_e5m2) or t.element_size() == 1:
                return g.all_gather(t.contiguous().view(_t12.uint8), dim=0).view(t.dtype)
            return g.all_gather(t.contiguous(), dim=0)

        def _rtx8_replicate_then_capture(self, *a, **k):
            try:
                from vllm.distributed import get_tp_group
                g = get_tp_group()
                if g.world_size > 1 and not _st12["done"]:
                    _st12["done"] = True
                    heads = []
                    for o in _gc12.get_objects():
                        try:
                            if isinstance(o, _PH12): heads.append(o)
                        except Exception:
                            pass
                    lm = globals().get("_lm10", {})
                    by_w = {}
                    for m in heads:
                        p = getattr(m, "weight", None)
                        if p is None: continue
                        sharded = getattr(m, "num_embeddings_per_partition", 0) < getattr(m, "num_embeddings_padded", 0)
                        if not sharded: continue
                        by_w.setdefault(id(p), (p, []))[1].append(m)
                    def key(item):
                        p, ms = item
                        shp = lm[id(p)][2] if id(p) in lm else tuple(p.data.shape)
                        return (tuple(shp), min(str(getattr(m, "prefix", "")) for m in ms))
                    items = sorted(by_w.values(), key=key)
                    keys = [key(it) for it in items]
                    if len(set(keys)) != len(keys):
                        print(f"[rtx8] lm_head replicate skipped: ambiguous head order {keys}", flush=True); items = []
                    for p, ms in items:
                        if id(p) in lm:
                            q, sc, shp = lm[id(p)]
                            qf, scf = _rtx8_gather_rows(g, q), _rtx8_gather_rows(g, sc)
                            lm[id(p)] = (qf, scf, (shp[0] * g.world_size, shp[1]))
                            what = f"fp8 codes {tuple(q.shape)} -> {tuple(qf.shape)}"
                        elif p.data.numel() > 0:
                            full = _rtx8_gather_rows(g, p.data); p.data = full
                            what = f"bf16 weight -> {tuple(full.shape)}"
                        else:
                            continue
                        for m in ms: m._rtx8_replicated = True
                        print(f"[rtx8] lm_head replicated ({len(ms)} module(s)): {what} (tp {g.world_size})", flush=True)
                    _t12.cuda.empty_cache()
            except Exception as e:
                print(f"[rtx8] lm_head replicate failed: {e!r}", flush=True)
            return _cap12(self, *a, **k)

        _mr12.GPUModelRunner.capture_model = _rtx8_replicate_then_capture
        _LP12 = _lp12.LogitsProcessor
        _gl12 = _LP12._get_logits

        def _rtx8_get_logits(self, hidden_states, lm_head, embedding_bias, skip_gather=False):
            if getattr(lm_head, "_rtx8_replicated", False) and not skip_gather:
                logits = self._apply_head(lm_head, hidden_states, embedding_bias)
                return logits[..., : self.org_vocab_size] if logits is not None else logits
            return _gl12(self, hidden_states, lm_head, embedding_bias, skip_gather)

        _LP12._get_logits = _rtx8_get_logits
        print("[rtx8] DS41_LMHEAD_REPLICATE hook installed (v2: fp8-aware)", flush=True)
except Exception as _e12:
    print(f"[rtx8] lm_head replicate hook not installed: {_e12!r}", flush=True)

# ===== rtx8: exact raw-int4 Engram TP all-gather (DS41_ENGRAM_AG4=1; module kernels/engram4, DS41_ENGRAM_AG4_DIR) =====
try:
    import os as _o17
    if _o17.environ.get("DS41_ENGRAM_AG4", "0") == "1":
        import sys as _s17
        _s17.path.insert(0, _o17.environ.get("DS41_ENGRAM_AG4_DIR", "/opt/recipe/kernels/engram4"))
        import engram_ag4 as _ea17
        _ea17.install()
        print("[rtx8] DS41_ENGRAM_AG4 hook installed", flush=True)
except Exception as _e17:
    print(f"[rtx8] engram raw-int4 all-gather hook not installed: {_e17!r}", flush=True)

# ===== rtx8: replicated Engram wkv (DS41_WKV_REPLICATE=1) =====
# Engram.wkv is a ColumnParallelLinear (in n_hash_cols*256, out 5*5120) with gather_output=True: every prefill chunk all-gathers
# its [T, 25600] bf16 output (~840 MB per 16K tokens, ~18 ms on this PCIe box, twice per chunk). Right before CUDA-graph capture
# the MXFP8 weight shards (+ F8_128x4 swizzled scales, row tiles of 128 so shards concatenate exactly) are all-gathered once and
# gather_output is turned off: each rank computes the full output locally (4x the small GEMM, no 840 MB gather).
try:
    import os as _o_wkv
    if _o_wkv.environ.get("DS41_WKV_REPLICATE", "0") == "1":
        import gc as _gc_wkv, torch as _t20
        from vllm.models.deepseek_v41.common import engram as _E_wkv
        from vllm.v1.worker.gpu import model_runner as _mr_wkv
        _cap_wkv = _mr_wkv.GPUModelRunner.capture_model
        _st_wkv = {"done": False}

        def _rtx8_wkv_then_capture(self, *a, **k):
            try:
                from vllm.distributed import get_tp_group
                g = get_tp_group()
                if g.world_size > 1 and not _st_wkv["done"]:
                    _st_wkv["done"] = True
                    mods = sorted([o for o in _gc_wkv.get_objects() if isinstance(o, _E_wkv.Engram)], key=lambda m: m.layer_hash_index)
                    mn = int(_o_wkv.environ.get("DS41_WKV_MIN_ROWS", "0"))   # >0: replicated copy only for rows >= mn (prefill)
                    for m in mods:
                        w = m.wkv
                        if not getattr(w, "gather_output", False) or w.weight.shape[0] % 128:
                            continue
                        import copy as _cp_wkv
                        full = _cp_wkv.copy(w); full._parameters = dict(w._parameters); full._buffers = dict(w._buffers)
                        for name in ("weight", "weight_scale"):
                            p = getattr(w, name)
                            t = g.all_gather(p.data.contiguous().view(_t20.uint8), dim=0).view(p.data.dtype)
                            setattr(full, name, _t20.nn.Parameter(t, requires_grad=False))
                        fi = getattr(w, "_ds41_fi", None)   # recipe DS41_DENSE_GEMV one-copy: swizzled FlashInfer scale copy
                        if fi is not None:
                            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import swizzle_mxfp8_scale
                            N_, K_ = full.weight.shape
                            s2 = full.weight_scale.data[:N_, :K_ // 32].contiguous()
                            fs = swizzle_mxfp8_scale(s2.view(fi[0].dtype) if s2.dtype != fi[0].dtype else s2, M=N_, K=K_).contiguous()
                            full._ds41_fi = (fs, None if fi[1] is None else g.all_gather(fi[1].contiguous(), dim=0))
                        full.gather_output = False
                        if hasattr(full, "output_size_per_partition"):
                            full.output_size_per_partition = full.weight.shape[0]
                        if mn <= 0:
                            m.wkv = full          # always replicated (shard params freed)
                        else:
                            orig = w.forward
                            def _fwd(x, *a_, _o=orig, _f=full, _mn=mn, **k_):
                                return _f.forward(x, *a_, **k_) if x.numel() // x.shape[-1] >= _mn else _o(x, *a_, **k_)
                            w.forward = _fwd
                            w._rtx8_full = full
                        print(f"[rtx8] engram wkv {m.layer_hash_index} replicated (min rows {mn}): weight {tuple(full.weight.shape)} "
                              f"scale {tuple(full.weight_scale.shape)} fi {None if fi is None else tuple(full._ds41_fi[0].shape)}", flush=True)
                    _t20.cuda.empty_cache()
            except Exception as e:
                print(f"[rtx8] wkv replicate failed: {e!r}", flush=True)
            return _cap_wkv(self, *a, **k)

        _mr_wkv.GPUModelRunner.capture_model = _rtx8_wkv_then_capture
        print("[rtx8] DS41_WKV_REPLICATE hook installed", flush=True)
except Exception as _e_wkv:
    print(f"[rtx8] wkv replicate hook not installed: {_e_wkv!r}", flush=True)

# DS41_MXFP8_TACTIC="N,K=t;...;*=t" (n2, 2026-11-07): prefill mm_mxfp8 with a fixed CUTLASS tactic per weight shape, straight to the runner.
# Autotune is off in serve.sh, so every shape otherwise takes the fallback, tactic 0 (128x32x128, no swap), through AutoTuner.choose_one per call.
# Tactics: 0/1 tile N 32, 2/3 tile N 64, 4/5 tile N 128; odd = swap_ab. Appended at the end of the file so Triton kernels above keep their cache keys.
try:
    import os as _osT
    _spT = _osT.environ.get("DS41_MXFP8_TACTIC", "")
    if _spT:
        import torch as _tT
        from vllm.utils import flashinfer as _vfiT
        _tabT = {}; _defT = 0
        for _p in _spT.split(";"):
            _k, _v = _p.split("=")
            if _k.strip() == "*":
                _defT = int(_v)
            else:
                _n, _kk = _k.split(","); _tabT[(int(_n), int(_kk))] = int(_v)
        _modT = [None, {}]

        def _ds41_mm_mxfp8(a, b, a_descale, b_descale, out=None, out_dtype=_tT.bfloat16, backend="cutlass", **kw):
            if backend != "cutlass" or a.ndim != 2:
                return _ds41_mm_mxfp8._orig(a, b, a_descale, b_descale, out=out, out_dtype=out_dtype, backend=backend, **kw)
            if _modT[0] is None:
                from flashinfer.gemm.gemm_base import _load_gemm_sm120_mxfp8_module
                _modT[0] = _load_gemm_sm120_mxfp8_module()
                print(f"[sitecustomize] DS41_MXFP8_TACTIC: direct runner, table {_tabT} default {_defT}", file=sys.stderr)
            dev = a.device
            ws = _modT[1].get(dev)
            if ws is None:
                ws = _modT[1][dev] = _tT.empty(32 << 20, dtype=_tT.uint8, device=dev)
            if out is None:
                out = _tT.empty((a.shape[0], b.shape[1]), device=dev, dtype=out_dtype)
            _modT[0].mxfp8_gemm(a, b.T, a_descale, b_descale, out, ws, _tabT.get((b.shape[1], b.shape[0]), _defT))
            return out

        _ds41_mm_mxfp8._orig = _vfiT.mm_mxfp8
        _vfiT.mm_mxfp8 = _ds41_mm_mxfp8
        print(f"[sitecustomize] DS41_MXFP8_TACTIC: {_spT}", file=sys.stderr)
except Exception as _eT:
    print(f"[sitecustomize] DS41_MXFP8_TACTIC hook failed: {_eT!r}", file=sys.stderr)

# DS41_MHC_OVERLAP=<mode> (2026-11-14; serve.sh sets 3 with CPU_EXPERTS=1, 0 = off): prefill mHC boundary of each decoder
# layer (>= 129 rows, eager only) through kernels/prefill_overlap; mode 3 = the post-mix and pre-norm in Triton kernels
# that keep both bf16 rounding points, on the caller stream.
import os as _p49o
if _p49o.environ.get("DS41_MHC_OVERLAP", "0") != "0":
    import sys as _p49s
    _p49s.path.insert(0,"/opt/recipe/kernels/prefill_overlap")
    from pf_overlap import install as _p49i
    _p49i(mode=int(_p49o.environ["DS41_MHC_OVERLAP"]))

# DS41_ACTQ_STRIDED=1 (2026-11-14; serve.sh sets it with CPU_EXPERTS=1): the DS41_WOA_ACTQ round trip reads the strided
# o_proj input of prefill calls directly (kernels/actq_strided; no contiguous copy; exact).
try:
    if _p49o.environ.get("DS41_ACTQ_STRIDED", "0") == "1":
        import sys as _n92s
        _n92s.path.insert(0, "/opt/recipe/kernels/actq_strided")
        from actq_strided import install as _n92i
        _n92i(_n92s.modules.get("sitecustomize"))
except Exception as _n92e:
    print(f"[n92] actq strided not installed: {_n92e!r}", flush=True)

# DS41_SPARSE_MLA_EPILOGUE=1 (2026-11-23; serve.sh sets it with CPU_EXPERTS=1 DS41_CPU_SPEEDUPS=3): the o_proj prologue of prefill
# calls (inverse RoPE + the DS41_WOA_ACTQ FP8 round trip) runs inside the epilogue of the sparse-MLA MG prefill kernel (FlashInfer's
# module rebuilt by kernels/build.sh sparse_mla_epilogue, mounted over the image's prebuilt one by serve.sh) and, where a prefill call
# has <= 64 rows, as one Triton pass writing the same contiguous tensor (kernels/sparse_mla_epilogue/n114_firq.py). Exact. Needs
# DS41_ACTQ_STRIDED=1. DS41_N114_FIRQ=0 / DS41_N114_ATTN=0 turn either part off.
if _p49o.environ.get("DS41_SPARSE_MLA_EPILOGUE", "0") == "1":
    import sys as _n114s
    if "actq_strided" in _n114s.modules:   # n114_firq looks the strided round trip up under this name
        _n114s.modules.setdefault("n92_actq", _n114s.modules["actq_strided"])
    try:
        _n114s.path.insert(0, "/opt/recipe/kernels/sparse_mla_epilogue")
        from n114_firq import install as _n114i
        _n114i(_n114s.modules.get("sitecustomize"))
    except Exception as _n114e:
        print(f"[n114] firq not installed: {_n114e!r}", flush=True)
    try:
        from n114_attn import install as _n114ai
        _n114ai()
    except Exception as _n114ae:
        print(f"[n114] attn not installed: {_n114ae!r}", flush=True)

# DS41_N154_FORMS=pp (2026-11-23; serve.sh sets it with CPU_EXPERTS=1 DS41_CPU_SPEEDUPS=3; unset or empty = off): the MXFP8 Pingpong
# CUTLASS kernel (kernels/mxfp8_pingpong, built into kernels/build/mxfp8_pingpong) for the five dense FP8 prefill sites at rows >=
# DS41_N154_MIN_ROWS (default 4096), bit-identical to the stock tactic-4 kernel.
try:
    if _p49o.environ.get("DS41_N154_FORMS", ""):
        import sys as _s154
        _s154.path.insert(0, "/opt/recipe/kernels/build/mxfp8_pingpong")
        _s154.path.insert(0, "/opt/recipe/kernels/mxfp8_pingpong")
        from n154_hook import install as _i154
        _i154()
except Exception as _e154:
    print(f"[n154] not installed: {_e154!r}", flush=True)

# ===== DS41_DYNSD_GRAPHS=1 (2026-11-28): decode CUDA graphs for dynamic speculative decoding =====
# With speculative_config.num_speculative_tokens_per_batch_size the target graph manager captures every capture size once per
# draft-length tier (decode query length q = k + 1). Two problems with the stock bookkeeping:
#   1. lookup gaps: _candidates groups descriptors by token count across tiers, and dispatch only looks at the group of the
#      next captured token count. When that group only holds another tier's graph (e.g. 9 requests x q=4 = 36 tokens, where
#      only the q=6 tier captured 36), the step silently runs eager.
#   2. dead graphs: a tier captures graphs for request counts its batch-size range never reaches (q=6 graphs up to 66 tokens
#      when k=5 is only used for 1-2 requests), costing capture time and graph memory, and sometimes running >64-row paths.
# This hook keeps, per tier, the graphs up to the smallest one covering the tier's largest batch, and rebuilds the lookup per
# tier so every token count maps to the smallest compatible graph of each tier. Replayed graphs are unchanged (exact).
try:
    import os as _oDS, sys as _sDS
    if _oDS.environ.get("DS41_DYNSD_GRAPHS", "0") == "1":
        from vllm.v1.worker.gpu import cudagraph_utils as _cguDS
        from vllm.config.compilation import CUDAGraphMode as _CGMDS
        _MgrDS = _cguDS.CudaGraphManager
        _initDS = _MgrDS._init_candidates

        def _ds41_dynsd_init_candidates(self):
            _initDS(self)
            try:
                vc = self.vllm_config
                sc = vc.speculative_config
                if not (sc is not None and sc.uses_dynamic_speculative_decoding()
                        and self.decode_query_len > vc.num_speculative_tokens):
                    return   # not the target manager of a dynamic-SD run (the drafter has one fixed query length)
                extra = self.decode_query_len - vc.num_speculative_tokens
                dense = _cguDS.build_dynamic_sd_schedule_lookup(
                    sc.num_speculative_tokens_per_batch_size, vllm_max_batch_size=self.max_num_reqs,
                    vllm_num_speculative_tokens=vc.num_speculative_tokens)
                maxb = {}
                for b in range(1, len(dense)):
                    q = dense[b] + extra
                    maxb[q] = max(maxb.get(q, 0), b)
                _live = int(_oDS.environ.get("DS41_LIVE_SD_UPTO", "0") or 0)   # every tier keeps graphs up to this batch
                if _live > 0:
                    for q in list(maxb):
                        maxb[q] = max(maxb[q], min(_live, self.max_num_reqs))
                n_before = sum(len(v) for v in self._capture_descs.values())
                pruned = {}
                for mode in list(self._capture_descs):
                    descs = self._capture_descs[mode]
                    cover = {}   # (q, ubatches) -> smallest num_reqs >= maxb[q]
                    for d in descs:
                        q = d.uniform_token_count
                        if q is None or d.num_reqs is None or q not in maxb:
                            continue
                        if d.num_reqs >= maxb[q]:
                            k = (q, d.num_ubatches)
                            cover[k] = min(cover.get(k, 1 << 30), d.num_reqs)

                    def keep(d):
                        q = d.uniform_token_count
                        if q is None or d.num_reqs is None:
                            return True
                        if q not in maxb:
                            return False      # a tier the schedule never selects
                        return d.num_reqs <= cover.get((q, d.num_ubatches), 1 << 30)
                    pruned[mode] = [d for d in descs if keep(d)]
                n_after = sum(len(v) for v in pruned.values())
                # rebuild the lookup per (mode, tier, ubatches)
                new = {}
                for mode in (_CGMDS.FULL, _CGMDS.PIECEWISE):
                    descs = pruned.get(mode, [])
                    for lora in self.lora_capture_cases:
                        groups = {}
                        for d in sorted((d for d in descs if d.num_active_loras == lora), key=lambda d: d.num_tokens):
                            groups.setdefault((d.uniform_token_count, d.num_ubatches), []).append(d)
                        for ds in groups.values():
                            start = 0
                            for d in ds:
                                for t in range(start, d.num_tokens + 1):
                                    new.setdefault((t, lora), []).append(d)
                                start = d.num_tokens + 1
                # every descriptor the lookup can return must be captured, and vice versa
                assert {id(d) for v in new.values() for d in v} <= {id(d) for v in pruned.values() for d in v}
                self._capture_descs = pruned      # both assigned together: a failure above keeps the stock state
                self._candidates = new
                tiers = sorted({(d.uniform_token_count, d.num_tokens) for v in self._capture_descs.values() for d in v
                                if d.uniform_token_count is not None})
                print(f"[sitecustomize] DS41_DYNSD_GRAPHS: tiers q->max batch {dict(sorted(maxb.items()))}; target decode graphs "
                      f"{n_before} -> {n_after}: {tiers}", file=_sDS.stderr, flush=True)
            except Exception as _e:
                print(f"[sitecustomize] DS41_DYNSD_GRAPHS error (stock lookup kept): {_e!r}", file=_sDS.stderr, flush=True)

        _MgrDS._init_candidates = _ds41_dynsd_init_candidates
        print("[sitecustomize] DS41_DYNSD_GRAPHS: per-tier decode graph lookup", file=_sDS.stderr)
except Exception as _eDS:
    print(f"[sitecustomize] DS41_DYNSD_GRAPHS hook failed: {_eDS!r}", file=__import__("sys").stderr)

# ===== DS41_LIVE_SD_FILE (2026-11-28): retune the draft length per batch size without a restart =====
# The scheduler (EngineCore process) picks each step's draft length from dynamic_sd_lookup[batch size]. With this set, every 64
# schedule() calls it checks the file's mtime; the file holds "batch:k,..." entries (batch <= DS41_LIVE_SD_UPTO, k one of the
# boot schedule's tiers, whose decode graphs DS41_DYNSD_GRAPHS / DS41_DSPARK_TIERS keep up to that batch). "reset" or an empty
# file restores the boot schedule. Changes are logged with the prefix [ds41-live-sd].
try:
    import os as _oLS, sys as _sLS
    _LS_PATH = _oLS.environ.get("DS41_LIVE_SD_FILE", "")
    if _LS_PATH:
        from vllm.v1.core.sched import scheduler as _schLS
        _LS_ORIG = _schLS.Scheduler.schedule
        _LS_UPTO = int(_oLS.environ.get("DS41_LIVE_SD_UPTO", "0") or 0)
        _LS_ST = {"n": 0, "mtime": None}
        # DS41_SD_LONG_CTX=<tokens> + DS41_SD_LONG_TABLE="batch:k,...": while the running requests average more than <tokens>
        # of context, those batch sizes use the long table (longer drafts cost more attention / indexer work per token at long
        # context: four 46K streams lost 9% with k=7 where short prompts gained 9-13%); otherwise the short table (the boot
        # schedule plus any live file override). Switched in place only when the state changes.
        _LS_LONG = int(_oLS.environ.get("DS41_SD_LONG_CTX", "0") or 0)
        _LS_LONG_TAB = {}
        for _p in _oLS.environ.get("DS41_SD_LONG_TABLE", "").replace(";", ",").split(","):
            if ":" in _p:
                _b, _k = (int(v) for v in _p.split(":"))
                _LS_LONG_TAB[_b] = _k

        def _ds41_sd_ctx_switch(self, lk):
            run = self.running
            if not run:
                return
            avg = sum(r.num_tokens for r in run) / len(run)
            want = avg > _LS_LONG
            if want == self.__dict__.get("_ds41_long", False):
                return
            short = self.__dict__.setdefault("_ds41_sd_short", list(lk))
            if want:
                tiers = set(v for v in short[1:] if v > 0)
                new = list(short)
                for b, kk in _LS_LONG_TAB.items():
                    if 1 <= b < len(new) and kk in tiers:
                        new[b] = kk
                lk[:] = new
            else:
                lk[:] = short
            self._ds41_long = want
            self._ds41_long_switches = self.__dict__.get("_ds41_long_switches", 0) + 1
            if self._ds41_long_switches <= 20 or self._ds41_long_switches % 500 == 0:
                print(f"[ds41-live-sd] {'long' if want else 'short'}-context table (avg context {avg:.0f} tokens, "
                      f"{len(run)} running): {lk[1:9]}", file=_sLS.stderr, flush=True)

        def _ds41_live_sd_schedule(self, *a, **k):
            lk = getattr(self, "dynamic_sd_lookup", None)
            if lk is not None and "_ds41_sd_base" not in self.__dict__:   # the boot schedule, before any switch
                self._ds41_sd_base = list(lk)
                self._ds41_sd_short = list(lk)
            if lk is not None and _LS_LONG > 0:
                try:
                    _ds41_sd_ctx_switch(self, lk)
                except Exception as _e:
                    print(f"[ds41-live-sd] context switch error: {_e!r}", file=_sLS.stderr, flush=True)
            if lk is not None:
                _LS_ST["n"] += 1
                if _LS_ST["n"] % 64 == 1:
                    try:
                        m = _oLS.stat(_LS_PATH).st_mtime
                    except OSError:
                        m = None
                    if m is not None and m != _LS_ST["mtime"]:
                        _LS_ST["mtime"] = m
                        try:
                            base = self.__dict__.setdefault("_ds41_sd_base", list(lk))
                            tiers = set(v for v in base[1:] if v > 0)
                            new = list(base)
                            txt = open(_LS_PATH).read().strip()
                            if txt and txt != "reset":
                                for part in txt.replace(";", ",").split(","):
                                    if ":" in part:
                                        b, kk = (int(v) for v in part.split(":"))
                                        if 1 <= b < len(new) and b <= _LS_UPTO and kk in tiers:
                                            new[b] = kk
                            lk[:] = new
                            self._ds41_sd_short = list(new)    # the context switch's short table
                            self._ds41_long = False            # re-evaluated on the next step
                            print(f"[ds41-live-sd] draft length by batch 1..{_LS_UPTO}: {new[1:_LS_UPTO + 1]} (file: {txt!r})",
                                  file=_sLS.stderr, flush=True)
                        except Exception as _e:
                            print(f"[ds41-live-sd] bad override ignored: {_e!r}", file=_sLS.stderr, flush=True)
            return _LS_ORIG(self, *a, **k)

        _schLS.Scheduler.schedule = _ds41_live_sd_schedule
        print(f"[sitecustomize] DS41_LIVE_SD_FILE: live draft-length override from {_LS_PATH} (batch <= {_LS_UPTO})", file=_sLS.stderr)
except Exception as _eLS:
    print(f"[sitecustomize] DS41_LIVE_SD_FILE hook failed: {_eLS!r}", file=__import__("sys").stderr)
