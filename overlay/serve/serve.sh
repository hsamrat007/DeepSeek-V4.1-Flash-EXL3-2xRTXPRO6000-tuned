#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1017 (calibrated EXL3 3-bit routed experts, int4 Engram, EXL3 3-bit DSpark drafter experts) with
# vLLM TP2 on 2x RTX PRO 6000 Blackwell (sm_120, 96 GB each). The defaults below are the configuration behind the model card
# numbers, except CPU_EXPERTS (see below).
# Memory layout: the most-used routed experts live in VRAM; the coldest 5,296 target experts (plans/plan-1017-agent30-c512.json,
# tuned for long agentic coding sessions; see plans/README.md) stay in pinned host RAM, and a 512-slot VRAM cache per GPU holds
# copies of the host experts that recent decode steps used most. Host experts run next to the VRAM experts: on a side stream
# that reads them over PCIe (default), or on a CPU core pool (CPU_EXPERTS=1). Prefill runs the VRAM experts through the
# decode-once kernel with int8 tensor-core math (kernels/xmoe_do_i8, EXL3_DO=1 DO_INT8=1). The Engram tables (int4) and the
# embedding table are pinned host RAM too, read over UVA. The container uses ~230 GiB of host RAM; CONTAINER_MEM caps it.
# CPU_EXPERTS=0 (default): GPU-only path, runs on any host with enough RAM.
# CPU_EXPERTS=1: host experts of decode steps and prefill chunks are computed by a per-GPU pool of CPU cores (cpuexp/): needs a
#   big AVX-512 host CPU with high memory bandwidth (tested: Threadripper PRO 9995WX, 96 cores, 8-channel DDR5-4800) and
#   cpuexp/build.sh run on this host. serve.sh runs cpuexp/check_host.sh first and falls back to CPU_EXPERTS=0 if it fails
#   (CPU_EXPERTS_STRICT=1: stop instead). On the tested host: +17% agentic decode in decode-only form, then -6% / -9%
#   agentic wall time (1 / 4 sessions) with prefill on the CPU too.
# Chat prompts are rendered and tokenized like the official DeepSeek API and tool calls are parsed from emitted DSML tokens only
# (patches/vllm/v41-encoder-api.diff, v41-parser-strict-dsml.diff, v41-namespaces-thinking.diff; the VLLM_DS41_* switches below,
# all on).
# Text and image input (VISION=1). Foreground; Ctrl-C removes the container. Requires API_KEY in the environment (clients send it as the Bearer token).
# PROFILE=2x (default): the 2-GPU configuration above. PROFILE=8x REPLICA=0|1: one of the two replicas of an 8x RTX PRO 6000
#   node (TP4 attention + EP4 experts on GPUs 0-3 or 4-7, every expert in VRAM, NUMA-pinned); serve/profile-8x.env holds its
#   settings and serve/serve-8x.sh starts both replicas. The settings below that the profile also sets are noted there.
# DS41_DRAFTER=released (default) | code: the DSpark head. code = drafter-code-k7/ in the pack (a head fine-tuned for code and
#   agentic tool-use workloads); the default for PROFILE=8x, an opt-in for PROFILE=2x (use with SPEC_K=7; README).
set -u
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${API_KEY:?set API_KEY}"
PROFILE=${PROFILE:-2x}
case $PROFILE in
  2x) ;;
  8x) source "$REPO/serve/profile-8x.env" || exit 1 ;;   # sets only what the caller left unset
  *) echo "PROFILE=$PROFILE: use 2x or 8x"; exit 1 ;;
esac
# Downloaded from Hugging Face, this script lives in <pack>/recipe/serve, so the pack is the recipe's parent directory.
if [[ -z ${PACK:-} && -f $REPO/../config.json ]]; then PACK=$(cd "$REPO/.." && pwd); fi
MODELS_DIR=${MODELS_DIR:-$HOME/models}
PACK=${PACK:-$MODELS_DIR/DeepSeek-V4.1-Flash-1017-EXL3-3bpw}
[[ $PACK == "$MODELS_DIR"/* ]] || MODELS_DIR=$(dirname "$PACK")   # the pack's parent is mounted at the same path
IMAGE=${IMAGE:-dsv41-flash-1017-exl3-3bpw-sm120}
NAME=${NAME:-dsv41-flash-exl3}
PORT=${PORT:-8000}
SERVED=${SERVED:-deepseek-v4.1-flash}
CACHE_DIR=${CACHE_DIR:-$REPO/.cache}        # TileLang/Triton/FlashInfer kernel caches (later boots mostly load)
CONTAINER_MEM=${CONTAINER_MEM:-260g}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1048576}      # 1M tokens (the model's full window); 524288 + KV_MEM=4294967296 = a 512K setup
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
MAX_BATCHED=${MAX_BATCHED:-16384}           # prefill chunk; 16K beats 8K on fan-out and 4-stream decode
KV_SET=${KV_MEM:+1}                         # 1 = the caller chose KV_MEM (then DS41_CPU_SPEEDUPS=3 keeps it)
KV_MEM=${KV_MEM:-4563402752}                # 4.25 GiB fp8 KV = 1,071,558 tokens: one full 1M request (5.25 GiB = 1.32M);
                                            #   CPU_EXPERTS=1 with DS41_CPU_SPEEDUPS=3 lays out the KV cache more compactly and
                                            #   defaults to 3020405760 (2.81 GiB) for the same 1M request
NO_CUSTOM_AR=${NO_CUSTOM_AR-1}              # vLLM's own custom all-reduce stays off (no gain here); DS41_CAR_PCIE_IPC below
LINEAR_BACKEND=${LINEAR_BACKEND-marlin}     # small dense MXFP8 layers; the big ones use the one-copy FP8 path below
XMOE_SET=${XMOE_EXT+1}                      # 1 = the caller chose XMOE_EXT (then CPU_EXPERTS=1 keeps it)
XMOE_EXT=${XMOE_EXT-xmoe}                   # kernels/build/xmoe (kernels/build.sh); empty = stock ExLlamaV3 exl3_moe;
                                            #   CPU_EXPERTS=1 defaults to xmoe_bulk (DS41_CPU_SPEEDUPS below)
EXL3_DO=${EXL3_DO-1}                        # 1 = decode-once prefill MoE kernel; 0 = the fused kernel
DO_INT8=${DO_INT8:-1}                       # with EXL3_DO=1: 1 = its int8 tensor-core build (kernels/build/xmoe_do_i8); 0 = the
                                            #   fp16 build (kernels/build/xmoe_do, bit-exact with the fused kernel's math)
UTIL=${UTIL:-0.92}
EAGER=${EAGER:-0}                           # 1 = no CUDA graphs
CG_REPLAY=${CG_REPLAY:-false}               # true = vLLM's decoder-replay CUDA graphs (upstream default; measured at parity here)
SPEC=${SPEC:-dspark}                        # none = no speculative decoding
SPEC_K=${SPEC_K:-5}                         # DSpark draft length; CAPTURE_SIZES must reach MAX_NUM_SEQS x (1 + SPEC_K)
SPEC_SCHEDULE=${SPEC_SCHEDULE:-}            # optional per-batch-size draft count, JSON [[from,to,k],...] (vLLM num_speculative_tokens_per_batch_size; SPEC_K = max)
DS41_DRAFTER=${DS41_DRAFTER:-released}      # released = the pack's DSpark head; code = drafter-code-k7/ (see the header)
DRAFTER_DIR=${DRAFTER_DIR:-$PACK/drafter-code-k7}
KV_OFFLOAD_GB=${KV_OFFLOAD_GB:-0}           # >0: vLLM's CPU KV offload tier of this many GB (native backend; the 8x profile: 150)
FI_ARCH=${FI_ARCH:-12.0f}
THINKING=${THINKING:-default}               # default = model decides (on, effort 50); off = force thinking off
VISION=${VISION:-1}                         # 1 = load the vision encoder (0.77 GiB bf16; images via the image_url API); 0 = text only
PLAN=${PLAN:-plan-1017-agent30-c512.json}   # host-expert plan in plans/; see plans/README.md
HOST_CACHE=${HOST_CACHE:-512}               # VRAM slots per GPU for copies of host experts; must match the plan (README there)
CPU_EXPERTS=${CPU_EXPERTS:-0}               # 1 = host experts on a CPU core pool (cpuexp/README.md); 0 = GPU-only (PCIe) path
CPU_EXPERTS_PREFILL=${CPU_EXPERTS_PREFILL:-1}   # with CPU_EXPERTS=1: also the host experts of prefill chunks
WARMUP=${WARMUP:-1}                         # compile the remaining TileLang/Triton kernels before serving clients
[[ -f $PACK/config.json ]] || { echo "no config.json in PACK=$PACK"; exit 1; }
DO_MOD=${EXL3_DO_MOD:-$([[ $DO_INT8 == 1 ]] && echo xmoe_do_i8 || echo xmoe_do)}
[[ $EXL3_DO != 1 || -d $REPO/kernels/build/$DO_MOD ]] || { echo "kernels/build/$DO_MOD missing: run kernels/build.sh (or DO_INT8=0 / EXL3_DO=0)"; exit 1; }
DS41_FP8AR=${DS41_FP8AR:-1}                 # 1 = 8-bit prefill all-reduce (kernels/fp8ar); 0 = the exact NCCL all-reduce
[[ $DS41_FP8AR != 1 || -d $REPO/kernels/build/fp8ar_ext ]] || { echo "kernels/build/fp8ar_ext missing: run kernels/build.sh (or DS41_FP8AR=0)"; exit 1; }
DS41_ROWTOPK=${DS41_ROWTOPK:-1}             # 1 = length-aware indexer decode top-k (kernels/rowtopk, exact); 0 = vLLM persistent_topk
[[ $DS41_ROWTOPK != 1 || -f $REPO/kernels/build/rowtopk/rowtopk.so ]] || { echo "kernels/build/rowtopk missing: run kernels/build.sh rowtopk (or DS41_ROWTOPK=0)"; exit 1; }
[[ -f $REPO/plans/$PLAN ]] || { echo "plans/$PLAN missing"; exit 1; }
[[ ${DS41_AR8_GRAPH:-0} != 1 || -d $REPO/kernels/build/fp8arg_ext ]] || { echo "kernels/build/fp8arg_ext missing: run kernels/build.sh fp8arg (or kernels/build.sh 8x)"; exit 1; }
case $DS41_DRAFTER in
  released) DRAFT_MODEL= ;;
  code) for i in 44 45 46; do [[ -f $DRAFTER_DIR/model-000$i-of-00048.safetensors ]] || { echo "DS41_DRAFTER=code: $DRAFTER_DIR/model-000$i-of-00048.safetensors missing (download drafter-code-k7/ from the repo)"; exit 1; }; done
        [[ $DRAFTER_DIR == "$MODELS_DIR"/* ]] || { echo "DRAFTER_DIR must be under MODELS_DIR=$MODELS_DIR (mounted into the container)"; exit 1; }
        DRAFT_MODEL=$DRAFTER_DIR ;;
  *) echo "DS41_DRAFTER=$DS41_DRAFTER: use released or code"; exit 1 ;;
esac
if [[ $CPU_EXPERTS == 1 ]]; then
  why=""
  [[ -f $REPO/cpuexp/build/libcpuexp_rt.so && -f $REPO/cpuexp/build/libcpuexp_gpu.so ]] || why="cpuexp/build missing: run cpuexp/build.sh on this host"
  [[ -n $why ]] || bash "$REPO/cpuexp/check_host.sh" || why="cpuexp/check_host.sh failed (see above)"
  if [[ -n $why ]]; then
    [[ ${CPU_EXPERTS_STRICT:-0} == 1 ]] && { echo "CPU_EXPERTS=1: $why"; exit 1; }
    echo "CPU_EXPERTS=1 requested but $why -> serving on the GPU-only path (CPU_EXPERTS=0)"; CPU_EXPERTS=0
  fi
fi
if [[ $CPU_EXPERTS == 1 ]]; then
  export EXL3_CPU_EXPERTS=1 EXL3_CPU_EXPERTS_LIB=${EXL3_CPU_EXPERTS_LIB:-/opt/recipe/cpuexp/build}
  [[ $CPU_EXPERTS_PREFILL == 1 ]] && export EXL3_CPU_EXPERTS_PREFILL=1
  # CPU runtime speedups (docs/CHANGELOG.md). DS41_CPU_SPEEDUPS=3 (default): all three sets below; 2: the 2026-11-08 and
  # 2026-11-14 sets (the previous revision's CPU runtime); 1: the 2026-11-08 set only; 0: none.
  DS41_CPU_SPEEDUPS=${DS41_CPU_SPEEDUPS:-3}
  # 2026-11-08: worker threads off the pool cores, CUTLASS tile 128 for prefill MXFP8, and three vLLM files mounted over the
  # image (skip layers 20-39 on placeholder chunks, tokenizer render memo).
  if (( DS41_CPU_SPEEDUPS >= 1 )); then
    export EXL3_CPU_EXPERTS_ISOLATE=${EXL3_CPU_EXPERTS_ISOLATE:-1} DS41_MXFP8_TACTIC=${DS41_MXFP8_TACTIC:-*=4}
    VP=/usr/local/lib/python3.12/dist-packages/vllm
    DOCKER_EXTRA="${DOCKER_EXTRA:-} -v $REPO/patches/vllm/decoder_replay_layers_skip.py:$VP/models/deepseek_v41/decoder_replay_layers.py:ro -v $REPO/patches/vllm/model_state_skip.py:$VP/models/deepseek_v41/nvidia/model_state.py:ro -v $REPO/patches/vllm/deepseek_v41_memo.py:$VP/tokenizers/deepseek_v41.py:ro"
  fi
  # 2026-11-14: the vllm-exl3 plugin module patches/vllm-exl3/exl3_cpu_speedups.py mounted over the image's (the prefill CPU /
  # GPU expert split and the fat-path copy skip below, lean routing prep only under EXL3_DO_MIN_TOKENS), the xmoe_bulk kernel
  # (kernels/build.sh xmoe_bulk), and these settings:
  if (( DS41_CPU_SPEEDUPS >= 2 )); then
    export EXL3_DO_MIN_TOKENS=${EXL3_DO_MIN_TOKENS:-128}               # decode-once prefill MoE from 128 tokens (was 257)
    export EXL3_CPU_PF_STREAM_M=${EXL3_CPU_PF_STREAM_M:-16}            # CPU prefill: experts with <= 16 rows read each linear once
    export EXL3_CPU_PF_TOP_SMALL=${EXL3_CPU_PF_TOP_SMALL:-10}          # eager calls of 257-4096 tokens: the 10 busiest host experts
    export EXL3_CPU_PF_TOP_SMALL_MIN=${EXL3_CPU_PF_TOP_SMALL_MIN:-257} #   run on the GPU (PCIe side kernel) instead of the CPU pool,
    export EXL3_CPU_PF_TOP_SMALL_MAX=${EXL3_CPU_PF_TOP_SMALL_MAX:-4096}
    export EXL3_CPU_PF_TOP_HI=${EXL3_CPU_PF_TOP_HI:-20}                #   and the 20 busiest from 1025 tokens
    export EXL3_CPU_PF_TOP_HI_MIN=${EXL3_CPU_PF_TOP_HI_MIN:-1025}
    export EXL3_FAT_SKIP_DEAD=${EXL3_FAT_SKIP_DEAD:-1}                 # fat path: no packed gate/up copy for distinct-suh experts
    export DS41_WKV_REPLICATE=${DS41_WKV_REPLICATE:-1} DS41_WKV_MIN_ROWS=${DS41_WKV_MIN_ROWS:-1024}   # Engram wkv replicated per
                                                                       #   rank for chunks >= 1024 rows (no all-gather)
    export DS41_MHC_OVERLAP=${DS41_MHC_OVERLAP:-3}                     # prefill mHC boundary kernels (kernels/prefill_overlap)
    export DS41_ACTQ_STRIDED=${DS41_ACTQ_STRIDED:-1}                   # wo_a FP8 round trip read from the strided input (exact)
    [[ -n $XMOE_SET ]] || XMOE_EXT=xmoe_bulk
    EXL3_SPEEDUPS_PY=exl3_cpu_speedups.py; (( DS41_CPU_SPEEDUPS >= 3 )) && EXL3_SPEEDUPS_PY=exl3_cpu_speedups3.py
    DOCKER_EXTRA="${DOCKER_EXTRA:-} -v $REPO/patches/vllm-exl3/$EXL3_SPEEDUPS_PY:/usr/local/lib/python3.12/dist-packages/vllm_exl3/exl3.py:ro"
  fi
  # 2026-11-23: the plugin module patches/vllm-exl3/exl3_cpu_speedups3.py (the 2026-11-14 module + MoE glue: routed output kept in
  # fp32 and cast once into the shared expert's sum, the shared expert on the side stream, EXL3_N108) and vLLM's MoE runner
  # (patches/vllm/moe_runner_glue.py) mounted over the image's; two prefill kernels from kernels/build.sh (sparse_mla_epilogue,
  # mxfp8_pingpong); the DSpark step changes in patches/vllm/dspark/; the compact KV layout and exact-size Engram tables of
  # patches/vllm/kv_layout/ (a .pth hook); vLLM's sparse-attention indexer with its logits buffer released early
  # (patches/vllm/sparse_attn_indexer_early_release.py); and these settings. Everything here is bit-exact except DS41_N216.
  if (( DS41_CPU_SPEEDUPS >= 3 )); then
    for f in sparse_mla_epilogue/sparse_mla_sm120.so mxfp8_pingpong/n154mx.so; do
      [[ -f $REPO/kernels/build/$f ]] || { echo "kernels/build/$f missing: run kernels/build.sh (or DS41_CPU_SPEEDUPS=2)"; exit 1; }
    done
    export DS41_SPARSE_MLA_EPILOGUE=${DS41_SPARSE_MLA_EPILOGUE:-1}     # o_proj prologue (inverse RoPE + FP8 round trip) in the epilogue
                                                                       #   of the sparse-MLA prefill kernel
    export DS41_N154_FORMS=${DS41_N154_FORMS-pp}                      # MXFP8 Pingpong GEMM for the five dense FP8 prefill sites
    export EXL3_N108=${EXL3_N108:-19}                                 # MoE glue (bit mask: 1 zero fill after the routing sync, 2 routed
                                                                       #   output in fp32 cast once into the shared expert's sum, 16 shared
                                                                       #   expert on vLLM's side stream; 0 = off)
    export DS41_DENSE_TABLE=${DS41_DENSE_TABLE:-/opt/recipe/kernels/sm120_dense_table_v3.json}   # decode GEMV tile table, 11
                                                                       #   entries retuned (each checked bit-identical)
    export DS41_N219=${DS41_N219-forms} DS41_N219_FORMS=${DS41_N219_FORMS:-P,V,M}   # DSpark step: padding of the drafter's inputs in
                                                                       #   one wide pass (P), greedy acceptance from vocabulary-parallel
                                                                       #   argmax ids (V), fused greedy draft step (M)
    export DS41_N197_F=${DS41_N197_F:-3}                              # compact KV layout of the latent / index-key group (1 = off)
    [[ -n $KV_SET ]] || KV_MEM=3020405760                             #   which fits the same 1,071,577 tokens in 2.81 GiB
    export DS41_ENGRAM_EXACT=${DS41_ENGRAM_EXACT:-1}                  # Engram tables in exact-size pinned buffers (about 41 GiB less
                                                                       #   host RAM than the caching allocator's power-of-two blocks)
    export DS41_N216=${DS41_N216-forms} DS41_N216_ALPHA=${DS41_N216_ALPHA:-1:0.1,2:0.2}   # skip the routed experts of draft rows the
                                                                       #   drafter's confidence product puts below alpha (0.1 with one
                                                                       #   request in the step, 0.2 with more); those rows are never
                                                                       #   accepted. Not shown bit-exact: a masked step matched an unmasked
                                                                       #   one only as often as two unmasked runs match each other; it
                                                                       #   passed the teacher-forced quality gates. DS41_N216= turns it
                                                                       #   off. Needs DS41_N219=forms with V and M.
    # On the tested host's CPU (96 cores in 12 L3 groups of 8): the pools on cores 0-41 / 48-89, and prefill jobs of up to 1,024
    # routes on 40 of a pool's 42 threads, which leaves whole cores to the launch threads. Other CPUs keep the derived pools.
    if [[ -z ${EXL3_CPU_EXPERTS_CPUS:-} ]] \
       && python3 -I -B -c "import sys; sys.path.insert(0, sys.argv[1]); import cpuexp_rt as C; sys.exit(0 if C.tested_layout_fits(C.cpu_topology()) else 1)" "$REPO/cpuexp" 2>/dev/null \
       && EXL3_CPU_EXPERTS_CPUS="0-41;48-89" bash "$REPO/cpuexp/check_host.sh" -q --no-build-check; then
      export EXL3_CPU_EXPERTS_CPUS="0-41;48-89" EXL3_CPU_PF_CAP=${EXL3_CPU_PF_CAP:-40} EXL3_CPU_PF_CAP_ROUTES=${EXL3_CPU_PF_CAP_ROUTES:-1024}
      echo "[serve] CPU host-expert pools on cores 0-41 / 48-89 (tested layout), prefill jobs of <= $EXL3_CPU_PF_CAP_ROUTES routes on $EXL3_CPU_PF_CAP threads"
    fi
    SP=/usr/local/lib/python3.12/dist-packages; DS=$SP/vllm/v1/worker/gpu/spec_decode/dspark; FI=$SP/flashinfer_jit_cache/providers/sm120f/jit_cache
    DOCKER_EXTRA="--init ${DOCKER_EXTRA:-} -v $REPO/patches/vllm/moe_runner_glue.py:$SP/vllm/model_executor/layers/fused_moe/runner/moe_runner.py:ro \
-v $REPO/kernels/build/sparse_mla_epilogue/sparse_mla_sm120.so:$FI/sparse_mla_sm120/sparse_mla_sm120.so:ro \
-v $REPO/patches/vllm/dspark/speculator.py:$DS/speculator.py:ro -v $REPO/patches/vllm/dspark/n219_hooks.py:$DS/n219_hooks.py:ro \
-v $REPO/patches/vllm/dspark/n219_kernels.py:$DS/n219_kernels.py:ro -v $REPO/patches/vllm/dspark/n207_kernels.py:$DS/n207_kernels.py:ro \
-v $REPO/patches/vllm/dspark/n216_hooks.py:$DS/n216_hooks.py:ro \
-v $REPO/patches/vllm/kv_layout:/n197hook:ro -v $REPO/patches/vllm/kv_layout/zz_n197.pth:$SP/zz_n197.pth:ro \
-v $REPO/patches/vllm/sparse_attn_indexer_early_release.py:$SP/vllm/model_executor/layers/sparse_attn_indexer.py:ro"
  fi
fi
[[ -z ${XMOE_EXT:-} || -d $REPO/kernels/build/$XMOE_EXT ]] || { echo "kernels/build/$XMOE_EXT missing: run kernels/build.sh (or XMOE_EXT= for the stock kernel)"; exit 1; }
export EXL3_DO EXL3_DO_MOD=$DO_MOD           # the plugin loads kernels/build/$EXL3_DO_MOD (EXL3_DO_DIR overrides the directory)
mkdir -p "$CACHE_DIR"
# Runtime knobs (all read by patches/vllm/sitecustomize.py or the patched vllm-exl3 plugin). Each can be overridden from the
# caller's environment; recipe/README.md explains them.
export EXL3_HOST_EXPERTS=${EXL3_HOST_EXPERTS:-/opt/recipe/plans/$PLAN}
export EXL3_HOST_CACHE=${EXL3_HOST_CACHE:-$HOST_CACHE}                     # VRAM cache of host experts (slots per GPU)
export EXL3_HOST_CACHE_HOT=${EXL3_HOST_CACHE_HOT:-1}                       # cached experts run in the hot (all-SM) decode launch
export EXL3_HOST_OVERLAP_SMS=${EXL3_HOST_OVERLAP_SMS:-32}                  # SMs for the cold (host) experts during decode
export EXL3_HOST_OVERLAP_SMS_PREFILL=${EXL3_HOST_OVERLAP_SMS_PREFILL:-64}  # ... during prefill
export EXL3_HOST_OVERLAP_GROUP=${EXL3_HOST_OVERLAP_GROUP:-16}
export EXL3_FAT_SLICE=${EXL3_FAT_SLICE:-0}
export EXL3_LEAN_PREP=${EXL3_LEAN_PREP:-1}                                 # lean routing prep on decode-sized calls
export EXL3_FUSED_PREP=${EXL3_FUSED_PREP:-1}                               # decode routing prep in one fused kernel
export EXL3_PREP_IO=${EXL3_PREP_IO:-1}                                     # ... which also writes the kernel's fp16 input
export DS41_MHC_SPLITS=${DS41_MHC_SPLITS:-80}                              # mHC prenorm GEMM split cap (stock 16)
export DS41_DENSE_GEMV=${DS41_DENSE_GEMV:-1}                               # split-K FP8 GEMV for dense layers at decode sizes
export DS41_ROUTER_SPLITK=${DS41_ROUTER_SPLITK:-1}                         # router GEMM split-K + Triton partial-sum reduce
export DS41_DENSE_ONE_COPY=${DS41_DENSE_ONE_COPY:-1}                       # big dense layers keep one FP8 copy (no Marlin repack)
export DS41_DENSE_GEMV_MAX=${DS41_DENSE_GEMV_MAX:-64} DS41_DENSE_MBLOCK=${DS41_DENSE_MBLOCK:-64}
export DS41_DENSE_PY=${DS41_DENSE_PY:-/opt/recipe/kernels/sm120_dense2.py}
export DS41_DENSE_TABLE=${DS41_DENSE_TABLE:-/opt/recipe/kernels/sm120_dense_table_v2.json}
export DS41_WOA_FP8=${DS41_WOA_FP8:-1}                                     # attention wo_a held FP8 (exact requantize)
export DS41_WOA_ACTQ=${DS41_WOA_ACTQ:-32}                                  # attention output rounded through FP8 before wo_a, as
export DS41_WOA_ACTQ_TRITON=${DS41_WOA_ACTQ_TRITON:-1}                     #   the 1017 reference does (one fused Triton pass)
export DS41_EMBED_HOST=${DS41_EMBED_HOST:-1}                               # embedding table in pinned host RAM
export DS41_INDEXER_BUF_MULT=${DS41_INDEXER_BUF_MULT:-8}                   # indexer prefill workspace = max_model_len x 8
export DS41_INDEXER_EXPAND_CAP=${DS41_INDEXER_EXPAND_CAP:-1}               # indexer decode block-table buffer trimmed
export DS41_ROPE_CAP=${DS41_ROPE_CAP:-1}                                   # rope cache sized to max_model_len
export DS41_FP8_LMHEAD=${DS41_FP8_LMHEAD:-1}                               # FP8 lm_head
export DS41_FUSE_ROUTER=${DS41_FUSE_ROUTER:-1}                             # decode fusions (bit-exact): router split-K reduce
export DS41_FUSE_HCPREP=${DS41_FUSE_HCPREP:-1}                             #   in the top-k kernel, cache hotness counts in the
export DS41_FUSE_IDX=${DS41_FUSE_IDX:-1}                                   #   routing prep, sparse-MLA top-k + pad fix, inverse
export DS41_FUSE_OPROJ=${DS41_FUSE_OPROJ:-1}                               #   RoPE + FP8 rounding of the attention output
export DS41_CAR=${DS41_CAR:-1} DS41_CAR_PCIE_IPC=${DS41_CAR_PCIE_IPC:-1}   # FlashInfer PCIe IPC all-reduce in the decode graphs
export DS41_FP8AR=${DS41_FP8AR:-1}                                         # prefill all-reduces (>= 256 rows): int8 + per-32 bf16
                                                                           #   scales pushed over PCIe P2P, bit-identical on both ranks
export DS41_ROWTOPK=${DS41_ROWTOPK:-1}                                     # indexer decode top-k reads only each row's valid prefix
                                                                           #   (vLLM's scales with max_model_len); exact, + bounded mask
export DENSE_HYBRID_M=${DENSE_HYBRID_M:-128}                               # FlashInfer MXFP8 for dense prefill rows > 128
# vLLM patches in the image (patches/vllm/v41-*.diff); each switch is on by default, 0 restores the previous behavior:
export VLLM_DS41_REPLAY_FINAL_WINDOW=${VLLM_DS41_REPLAY_FINAL_WINDOW:-1}   # decoder replay: chunks the prompt's final window
                                                                           #   cannot read keep one placeholder row (exact)
export VLLM_DS41_SEGMENT_ENCODE=${VLLM_DS41_SEGMENT_ENCODE:-1}             # control tokens only from the template; client text
                                                                           #   that spells one stays plain text
export VLLM_DS41_EFFORT_ALIASES=${VLLM_DS41_EFFORT_ALIASES:-1}             # reasoning_effort minimal/medium/ultra accepted
export VLLM_DS41_API_TOOLS=${VLLM_DS41_API_TOOLS:-1}                       # tool schemas as {name, description, parameters}
export VLLM_DS41_API_SYSTEM=${VLLM_DS41_API_SYSTEM:-1}                     # tools + response format in a leading system message
export VLLM_DS41_API_SYSTEM_CLEAN=${VLLM_DS41_API_SYSTEM_CLEAN:-1}         # billing-header prefix stripped, empty system dropped
export VLLM_DS41_DEVELOPER_AS_SYSTEM=${VLLM_DS41_DEVELOPER_AS_SYSTEM:-1}   # a developer message is a system message
export VLLM_DS41_RESPONSE_FORMAT=${VLLM_DS41_RESPONSE_FORMAT:-1}           # response_format json_object / json_schema rendered
export VLLM_DS41_TOOL_CHOICE_NONE=${VLLM_DS41_TOOL_CHOICE_NONE:-1}         # tool_choice none renders no tools
export VLLM_DS41_SYSTEM_TURN=${VLLM_DS41_SYSTEM_TURN:-1}                   # system-only prompt gets the assistant header
export VLLM_DS41_DSML_STRICT=${VLLM_DS41_DSML_STRICT:-1}                   # tool calls only from emitted DSML tokens
export VLLM_DS41_NAMESPACES=${VLLM_DS41_NAMESPACES:-1}                     # tool namespaces render as "ns::name" (1017 reference)
export VLLM_DS41_THINKING_PRECEDENCE=${VLLM_DS41_THINKING_PRECEDENCE:-1}   # thinking=false wins over reasoning_effort
extra=()
# default: these sizes up to MAX_NUM_SEQS x (1 + SPEC_K), plus that maximum (8 seqs x (1 + 5 DSpark tokens) = 48)
if [[ -z ${CAPTURE_SIZES:-} ]]; then
  cmax=$(( MAX_NUM_SEQS * (1 + $([[ $SPEC == dspark ]] && echo "$SPEC_K" || echo 0)) )); CAPTURE_SIZES=""
  for c in 1 2 4 6 8 12 16 24 32 48 64 96 128 192 256 384 512; do (( c < cmax )) && CAPTURE_SIZES+="$c "; done; CAPTURE_SIZES+="$cmax"
fi
[[ $EAGER == 1 ]] && extra+=(--enforce-eager) || extra+=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","custom_ops":["all"],"cudagraph_decoder_replay":'"$CG_REPLAY"'}' --cudagraph-capture-sizes $CAPTURE_SIZES)
[[ -n ${NO_CUSTOM_AR:-} ]] && extra+=(--disable-custom-all-reduce)
[[ -n ${LINEAR_BACKEND:-} ]] && extra+=(--linear-backend "$LINEAR_BACKEND")
[[ $THINKING == off ]] && extra+=(--default-chat-template-kwargs '{"thinking":false,"reasoning_effort":"low"}')
[[ $SPEC == dspark ]] && extra+=(--speculative-config '{"method":"dspark",'"${DRAFT_MODEL:+\"model\":\"$DRAFT_MODEL\",}"'"num_speculative_tokens":'"$SPEC_K"','"${SPEC_SCHEDULE:+\"num_speculative_tokens_per_batch_size\":$SPEC_SCHEDULE,}"'"draft_sample_method":"probabilistic"}')
[[ $KV_OFFLOAD_GB != 0 ]] && extra+=(--kv-offloading-size "$KV_OFFLOAD_GB" --kv-offloading-backend native)
# pass-through into the container: EXL3_*/VLLM_EXL3_*, DS41_*, VLLM_DS41_*, XMOE_*, NCCL_PROTO/ALGO, DENSE_HYBRID_M
PASS_ENV=$(env | grep -E "^(VLLM_EXL3_[A-Z0-9_]+|EXL3_[A-Z0-9_]+|DS41_[A-Z0-9_]+|VLLM_DS41_[A-Z0-9_]+|XMOE_[A-Z_]+|NCCL_PROTO|NCCL_ALGO|DENSE_HYBRID_M)=" | sed "s/^/-e /" | tr "\n" " ")
# an image built before the v41-* vLLM patches would ignore the VLLM_DS41_* switches: say so (docker/build.sh labels its series)
docker image inspect -f '{{index .Config.Labels "ds41.vllm.series"}}' "$IMAGE" 2>/dev/null | grep -q v41-parser-strict-dsml \
  || echo "[serve] WARNING: image $IMAGE predates this recipe's vLLM patches (no ds41.vllm.series label): rebuild it with docker/build.sh"
docker image inspect -f '{{index .Config.Labels "ds41.vllm.series"}}' "$IMAGE" 2>/dev/null | grep -q v41-namespaces-thinking \
  || echo "[serve] NOTE: image $IMAGE predates patches/vllm/v41-namespaces-thinking.diff (tool namespaces, thinking precedence): rebuild it with docker/build.sh"
if [[ ${DS41_IDX_CHUNK:-0} == 1 ]] && ! docker image inspect -f '{{index .Config.Labels "ds41.vllm.series"}}' "$IMAGE" 2>/dev/null | grep -q v41-indexer-chunked-decode; then
  echo "[serve] DS41_IDX_CHUNK=1 needs patches/vllm/v41-indexer-chunked-decode.diff in the image: rebuild it with docker/build.sh (or MAX_MODEL_LEN=524288 DS41_IDX_CHUNK=0)"; exit 1
fi

cleanup() { [ -n "${WPID:-}" ] && kill $WPID 2>/dev/null; docker rm -f "$NAME" >/dev/null 2>&1; }
trap 'cleanup; exit 130' INT TERM
echo "[serve] profile $PROFILE${REPLICA:+ replica $REPLICA}, GPUs ${DOCKER_GPUS:-all}, TP ${TP:-2}, DSpark $([[ $SPEC == dspark ]] && echo "k=$SPEC_K${SPEC_SCHEDULE:+ schedule $SPEC_SCHEDULE} head $DS41_DRAFTER" || echo off)"
echo "[serve] pack $PACK, image $IMAGE, plan $PLAN, host cache $EXL3_HOST_CACHE, CPU host experts $([[ $CPU_EXPERTS == 1 ]] && echo "on (prefill $CPU_EXPERTS_PREFILL)" || echo off), 8-bit prefill all-reduce $([[ $DS41_FP8AR == 1 ]] && echo on || echo off), decode-once kernel $([[ $EXL3_DO == 1 ]] && echo $DO_MOD || echo off), MoE kernel ${XMOE_EXT:-stock}"
if [[ $WARMUP == 1 ]]; then
  ( t0=$(date +%s); until curl -sf -o /dev/null -H "Authorization: Bearer $API_KEY" "http://127.0.0.1:$PORT/v1/models"; do sleep 5; [ $(( $(date +%s)-t0 )) -gt 3600 ] && exit 0; done
    echo "[warmup] start"; w0=$(date +%s)
    req() { curl -s -o /dev/null -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' "http://127.0.0.1:$PORT/v1/completions" \
      -d "{\"model\":\"$SERVED\",\"prompt\":\"$(python3 -c "print(('warm up the kernels with some text. ' * $1).strip())")\",\"max_tokens\":$2,\"temperature\":0}"; }
    req 400 24; req 1600 24; for i in 1 2 3 4; do req 300 48 & done; wait; req 12 64
    echo "[warmup] done in $(( $(date +%s)-w0 ))s" ) &
  WPID=$!
fi
docker run --rm --name "$NAME" --gpus "${DOCKER_GPUS:-all}" ${DOCKER_EXTRA:-} --network host --ipc host --shm-size 32g \
  --memory="$CONTAINER_MEM" --memory-swap="$CONTAINER_MEM" --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
  -v "$MODELS_DIR":"$MODELS_DIR":ro -v "$CACHE_DIR":/root/.cache -v "$REPO":/opt/recipe:ro \
  -v "$REPO/patches/vllm/sitecustomize.py":/usr/lib/python3.12/sitecustomize.py:ro \
  ${XMOE_EXT:+-e XMOE_EXT=$XMOE_EXT} \
  -e TORCH_CUDA_ARCH_LIST=12.0a -e FLASHINFER_CUDA_ARCH_LIST="$FI_ARCH" -e FLASHINFER_DISABLE_VERSION_CHECK=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-0} \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  ${NO_CUSTOM_AR:+-e PYTORCH_CUDA_ALLOC_CONF=${ALLOC_CONF-expandable_segments:True}} \
  -e VLLM_PLUGINS=vllm_exl3 -e DSV41_ENGRAM_DISK=0 -e DSV41_ENGRAM_INT4=1 -e VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD=0 \
  -e NCCL_CUMEM_ENABLE=0 -e NCCL_DEBUG=WARN \
  -e TILELANG_CACHE_DIR=/root/.cache/tilelang -e TRITON_CACHE_DIR=/root/.cache/triton \
  $PASS_ENV \
  --entrypoint vllm "$IMAGE" serve "$PACK" \
  --tensor-parallel-size "${TP:-2}" ${PARALLEL_ARGS:-} --host 0.0.0.0 --port "$PORT" --api-key "$API_KEY" \
  --max-model-len "$MAX_MODEL_LEN" --kv-cache-dtype fp8 --kv-cache-memory "$KV_MEM" \
  --gpu-memory-utilization "$UTIL" --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_BATCHED" \
  --kernel-config '{"enable_flashinfer_autotune":false,"enable_jit_warmup":false}' \
  --block-size 64 --quantization exl3 $([[ $VISION == 1 ]] || echo --language-model-only) \
  --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --served-model-name "$SERVED" --trust-remote-code "${extra[@]}" ${EXTRA_ARGS:-}
rc=$?; cleanup; exit $rc
