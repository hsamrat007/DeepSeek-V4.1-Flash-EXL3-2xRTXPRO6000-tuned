"""End-to-end check of the CPU expert leg (GPU publish -> CPU pool -> GPU wait + combine) with fp32 vs fp16 result rows
(cfg.reserved[3], hdr.res_sel bit 1), on one GPU, both GPU wait modes. Random host experts; compares the combined outputs.
Run in the serving image: python3 test_res16_e2e.py <libdir> <cpus>"""
import ctypes as C, sys, time
import torch

sys.path.insert(0, "/opt/recipe/cpuexp")
import cpuexp_rt as CR

LIB, CPUS = sys.argv[1], CR.parse_cpus(sys.argv[2])
H, I, NE, MAXT = 5120, 1152, 384, 128
dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
G = CR.load_gpu(LIB); L = CR.load_rt(LIB)
assert G.cpg_init(0) == 0, G.cpg_last_error()
g = torch.Generator().manual_seed(11)
host_ids = list(range(0, NE, 12))[:24]
keep, descs = [], [CR.CeExpertDesc() for _ in range(NE)]
for e in host_ids:
    tr = [torch.randint(-32768, 32767, sh, dtype=torch.int16, generator=g) for sh in ((H // 16, I // 16, 48),) * 2 + ((I // 16, H // 16, 48),)]
    sv = [((torch.randint(0, 2, (n,), generator=g).float() * 2 - 1) * 0.05).half() for n in (H, I, H, I, I, H)]
    keep += tr + sv
    descs[e] = CR.CeExpertDesc(g_tr=tr[0].data_ptr(), u_tr=tr[1].data_ptr(), d_tr=tr[2].data_ptr(), g_suh=sv[0].data_ptr(),
                               g_svh=sv[1].data_ptr(), u_suh=sv[2].data_ptr(), u_svh=sv[3].data_ptr(), d_suh=sv[4].data_ptr(),
                               d_svh=sv[5].data_ptr())


def make_rt(res16):
    cfg = CR.default_cfg(H=H, I=I, max_T=MAXT, max_rows=768, prec=2, rank=5, sched=2, prof_every=0)
    cfg.reserved[2] = 50; cfg.reserved[3] = res16
    nbytes = int(L.cert_mbox_bytes(H, MAXT)); dptr = C.c_uint64(0)
    host = G.cpg_mbox_alloc(nbytes, C.byref(dptr))
    rt = CR.CpuRuntime(L, cfg, CPUS, mbox_host=int(host), mbox_bytes=nbytes)
    rt.register(0, descs, 0)
    return rt, int(dptr.value)


scratch = torch.zeros(int(G.cpg_scratch_ints()), dtype=torch.int32, device=dev)


def run(rt, mbox_dev, T, wait_mode, seed):
    r = torch.Generator().manual_seed(seed)
    xh = (torch.randn(T, H, generator=r) * 0.5).half().to(dev)
    # routes: every token picks 3 host experts (cold, count > 0) and 3 "hot" ones (negative counts: skipped, offsets kept)
    hot = [e for e in range(NE) if e not in host_ids]
    picks = []
    for t in range(T):
        ch = torch.randperm(len(host_ids), generator=r)[:3].tolist()
        hh = torch.randperm(len(hot), generator=r)[:3].tolist()
        picks += [(host_ids[c], t) for c in ch] + [(hot[c], t) for c in hh]
    picks.sort()
    cnt = torch.zeros(NE + 1, dtype=torch.long)
    for e, _ in picks:
        cnt[e] += 1
    signed = torch.where(torch.tensor([e in host_ids for e in range(NE)] + [False]), cnt, -cnt)
    tok = torch.tensor([t for _, t in picks], dtype=torch.long, device=dev)
    w = (torch.rand(len(picks), generator=r) * 0.3 + 0.05).half().to(dev)
    out = torch.zeros(T, H, dtype=torch.float32, device=dev)
    signed = signed.to(dev)
    a = CR.CpgLaunch(); a.mbox_dev = mbox_dev
    a.xh, a.cnt, a.tok, a.w, a.out, a.scratch = xh.data_ptr(), signed.data_ptr(), tok.data_ptr(), w.data_ptr(), out.data_ptr(), scratch.data_ptr()
    a.slot, a.T, a.H, a.n_exp, a.N, a.max_T, a.limit, a.pub_ctas = 0, T, H, NE, int(tok.numel()), MAXT, 0.0, 0
    a.wait_mode, a.wait_ctas = wait_mode, 8
    s = torch.cuda.Stream(dev)
    rc = G.cpg_enqueue(C.c_void_p(s.cuda_stream), C.byref(a))
    assert rc == 0, (rc, G.cpg_last_error())
    s.synchronize()
    return out.cpu()


ok = True
for wait_mode in (0, 1):
    for T in (6, 64, 128):
        outs = {}
        for res16 in (0, 1):
            rt, md = make_rt(res16)
            outs[res16] = [run(rt, md, T, wait_mode, 100 + T + k) for k in range(3)]
            st = rt.stats(); rt.close()
            assert st["errors"] == 0 and st["rescues"] == 0, st
        for k in range(3):
            a32, a16 = outs[0][k], outs[1][k]
            sc = a32.abs().max().item()
            rel = (a32 - a16).abs().max().item() / max(sc, 1e-30)
            fin = bool(torch.isfinite(a16).all())
            nz = int((a32 != 0).any(dim=1).sum())
            good = fin and rel < 2e-3 and sc > 0 and nz == T
            ok &= good
            print(f"wait {wait_mode} T {T:3d} run {k}: max|out| {sc:.3e} rows nonzero {nz}/{T} max rel diff fp16 vs fp32 {rel:.2e} {'OK' if good else 'BAD'}")
print("ALL OK" if ok else "FAILED")
