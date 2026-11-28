"""mHC post + delayed pre (vLLM mhc_fused_post_pre_delayed_tilelang, the decode path) with the stock pre-norm kernel
(one 96-thread CTA per token: 32 mix threads + 64 collapse threads) vs patched copies with more collapse threads.
Times the whole op under CUDA graph replay at decode token counts and compares every output. Run in the serving image:
  python3 test_mhc.py "96,160,288,544" "8,12,16,24,32" """
import importlib.util, os, re, sys
import torch

THREADS = [int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "96,160,288,544").split(",")]
TOKS = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "8,12,16,24,32").split(",")]
from vllm.model_executor.kernels.mhc import tilelang as MT
from vllm.model_executor.kernels.mhc import warmup as MW
from vllm.model_executor.kernels.mhc import tilelang_kernels as TK

src = open(TK.__file__).read()
fn_at = src.index("def mhc_pre_big_fuse_with_norm_tilelang(")
k_at = src.index("with T.Kernel(num_tokens, threads=96) as i:", fn_at)
mods = {}
for th in THREADS:
    if th == 96:
        mods[th] = TK.mhc_pre_big_fuse_with_norm_tilelang
        continue
    p = src[:k_at] + f"with T.Kernel(num_tokens, threads={th}) as i:" + src[k_at + len("with T.Kernel(num_tokens, threads=96) as i:"):]
    path = f"/tmp/mhc_tk_t{th}.py"
    open(path, "w").write(p)
    sp = importlib.util.spec_from_file_location(f"mhc_tk_t{th}", path)
    m = importlib.util.module_from_spec(sp); sys.modules[sp.name] = m; sp.loader.exec_module(m)
    mods[th] = m.mhc_pre_big_fuse_with_norm_tilelang

dev = torch.device("cuda")
H, HC = 5120, 4
MIX = HC * (HC + 2)
g = torch.Generator(device=dev).manual_seed(0)


def inputs(T):
    r = lambda *s: torch.randn(*s, device=dev, generator=g)
    return dict(x=(r(T, H) * 0.5).bfloat16(), residual=(r(T, HC, H) * 0.5).bfloat16(), post_layer_mix=r(T, HC, 1).abs() * 0.5,
                comb_res_mix=r(T, HC, HC).abs() * 0.3, fn=r(MIX, HC * H) * 0.01, hc_scale=torch.tensor([0.5, 0.5, 0.5], device=dev),
                hc_base=r(MIX) * 0.1, pre_mix=r(T, HC).abs() * 0.5, norm_weight=(r(H) * 0.1 + 1).bfloat16())


def call(a, capture_aux=False):
    return MT.mhc_fused_post_pre_delayed_tilelang(a["x"], a["residual"], a["post_layer_mix"], a["comb_res_mix"], a["fn"], a["hc_scale"],
                                                   a["hc_base"], 1e-6, 1e-6, 1e-6, 1.0, 20, pre_mix=a["pre_mix"],
                                                   norm_weight=a["norm_weight"], norm_eps=1e-6, capture_aux=capture_aux)


def timed(a, reps=40, capture_aux=False):
    for _ in range(3):
        call(a, capture_aux)
    torch.cuda.synchronize()
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.stream(st):
        call(a, capture_aux); torch.cuda.synchronize()
        with torch.cuda.graph(gr, stream=st):
            for _ in range(reps):
                call(a, capture_aux)
    torch.cuda.synchronize()
    ts = []
    for _ in range(7):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); gr.replay(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3 / reps)
    return sorted(ts)[3]


for aux in (False, True):
    print(f"--- capture_aux={aux}")
    for T in TOKS:
        a = inputs(T)
        ref = None; line = []
        for th in THREADS:
            MW.MHC_PRE_NORM_KERNEL.kernel = mods[th]
            MW.MHC_PRE_NORM_KERNEL._compiled_cache.clear()
            try:
                out = [o.clone() for o in call(a, aux)]
                t = timed(a, capture_aux=aux)
            except Exception as exc:
                line.append(f"t{th}: FAIL {type(exc).__name__}: {str(exc)[:80]}")
                continue
            if ref is None:
                ref = out
                line.append(f"t{th}: {t:6.2f} us")
            else:
                same = all(torch.equal(o, r) for o, r in zip(out, ref))
                md = max(((o.float() - r.float()).abs().max().item() / max(r.float().abs().max().item(), 1e-30)) for o, r in zip(out, ref) if o.numel())
                line.append(f"t{th}: {t:6.2f} us ({'identical' if same else f'max rel diff {md:.1e}'})")
        print(f"T {T:3d} | " + " | ".join(line), flush=True)
print("MHC_DONE")
