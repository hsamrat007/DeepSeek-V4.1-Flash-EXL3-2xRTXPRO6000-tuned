

# ---- decode CPU/PCIe hybrid for host experts (EXL3_CPU_HYB=1, off by default) --------------------------------
# At high concurrency the CPU pool is bound by host DRAM bandwidth, and the GPUs can still read host RAM over PCIe at the same
# time (measured on our host: CPU pools 293 GB/s + GPU H2D 57 GB/s concurrently). In decode MoE calls with at least
# EXL3_CPU_HYB_MIN_T tokens, the P busiest cold experts (host-resident, not VRAM-cached; most rows first, then lowest id) run in the
# PCIe group kernel on a second side stream with EXL3_CPU_HYB_SMS SMs (exact fp16 GPU math), the other cold experts on the CPU pool,
# the hot experts on the remaining SMs. P is read on the GPU from a table indexed by the call's token count, so it can be retuned
# live without recapturing graphs: EXL3_CPU_HYB_P ("min_tokens:P,...", default "33:1,65:2,97:3") at boot, then the file
# EXL3_CPU_HYB_FILE (same syntax) whenever its mtime changes (checked every 200 steps). P = 0 leaves the PCIe launch empty.
_CPU_HYB = os.environ.get("EXL3_CPU_HYB", "0") == "1"
_CPU_HYB_SMS = max(8, int(os.environ.get("EXL3_CPU_HYB_SMS", "16") or 16) // 8 * 8)
_CPU_HYB_MIN_T = max(1, int(os.environ.get("EXL3_CPU_HYB_MIN_T", "33") or 33))
_CPU_HYB_SPEC = os.environ.get("EXL3_CPU_HYB_P", "33:1,65:2,97:3")
_CPU_HYB_FILE = os.environ.get("EXL3_CPU_HYB_FILE", "/root/.cache/ds41_hyb_p.txt")
_HYB_NT = 129
_HYB_TAB: dict = {}
_HYB_STATE = {"mtime": None, "n": 0}
_HYB_KERNEL = None


def _hyb_parse(spec: str) -> list:
    pts = []
    for part in spec.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(":")
        pts.append((int(k), max(0, int(v))))
    pts.sort()
    tab = [0] * _HYB_NT
    for t in range(_HYB_NT):
        for k, v in pts:
            if t >= k:
                tab[t] = v
    return tab


def _hyb_table(dev):
    t = _HYB_TAB.get(dev)
    if t is None:
        t = _HYB_TAB[dev] = torch.tensor(_hyb_parse(_CPU_HYB_SPEC), dtype=torch.int32, device=dev)
        logger.info("EXL3 CPU/PCIe hybrid ON: >= %d tokens, %d SMs for the PCIe leg, P table %s (live file %s)",
                    _CPU_HYB_MIN_T, _CPU_HYB_SMS, _CPU_HYB_SPEC, _CPU_HYB_FILE)
    return t


def _hyb_poll():
    _HYB_STATE["n"] += 1
    if _HYB_STATE["n"] % 200 or not _HYB_TAB:
        return
    try:
        m = os.stat(_CPU_HYB_FILE).st_mtime
    except OSError:
        return
    if m == _HYB_STATE["mtime"]:
        return
    _HYB_STATE["mtime"] = m
    with open(_CPU_HYB_FILE) as f:
        spec = f.read().strip()
    vals = torch.tensor(_hyb_parse(spec), dtype=torch.int32)
    for t in _HYB_TAB.values():
        t.copy_(vals)
    logger.info("EXL3 CPU/PCIe hybrid: P table <- %s", spec)


def _hyb_kernel():
    global _HYB_KERNEL
    if _HYB_KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=["N", "T"])
        def _hyb_split(cold_ptr, ptab_ptr, cpu_ptr, gpu_ptr, N, T, BLOCK: tl.constexpr, CH: tl.constexpr):
            # cold counts: > 0 = cold expert with routes; <= 0 = hot / none (|value| keeps the row offsets). Last entry = sentinel.
            i = tl.arange(0, BLOCK)
            c = tl.load(cold_ptr + i, mask=i < N, other=0)
            act = (c > 0) & (i < N - 1)
            P = tl.load(ptab_ptr + T)
            rank = tl.zeros([BLOCK], dtype=tl.int32)
            for j0 in range(0, BLOCK, CH):
                j = j0 + tl.arange(0, CH)
                cj = tl.load(cold_ptr + j, mask=j < N - 1, other=0)
                better = (cj[None, :] > 0) & ((cj[None, :] > c[:, None]) | ((cj[None, :] == c[:, None]) & (j[None, :] < i[:, None])))
                rank += tl.sum(better.to(tl.int32), axis=1)
            sel = act & (rank < P)
            ac = tl.where(c < 0, -c, c)
            tl.store(cpu_ptr + i, tl.where(sel, -ac, c), mask=i < N)
            tl.store(gpu_ptr + i, tl.where(sel, c, -ac), mask=i < N)

        _HYB_KERNEL = _hyb_split
    return _HYB_KERNEL


def _hyb_split_counts(cold_count, tokens):
    n = int(cold_count.numel())
    cpu = torch.empty_like(cold_count)
    gpu = torch.empty_like(cold_count)
    blk = 1 << max(5, (n - 1).bit_length())
    _hyb_kernel()[(1,)](cold_count, _hyb_table(cold_count.device), cpu, gpu, n, min(int(tokens), _HYB_NT - 1),
                        BLOCK=blk, CH=32, num_warps=8)
    return cpu, gpu


def _hyb_ready(layer, x2d) -> bool:
    if not _CPU_HYB or int(x2d.shape[0]) < _CPU_HYB_MIN_T:
        return False
    try:
        import exllamav3_ext
    except Exception:
        return False
    temps = getattr(layer, "_exl3_fused_temps", None)
    ok = (temps is not None and all(getattr(exllamav3_ext, f, None) is not None
                                    for f in ("xmoe_set_force_group", "xmoe_set_lock_slot", "xmoe_set_sm_budget"))
          and int(temps[0].shape[0]) > _CPU_HYB_SMS // 8 + 1)
    return ok


def _cpu_hyb_split_launch(layer, x2d, xh, out, standard_count, token_sorted, weight_sorted, fp_cold, fp_hot, args, fn,
                          n_active_host, limit) -> bool:
    """_cpu_split_launch with the P busiest cold experts on the PCIe group kernel. False = declined (nothing joined yet)."""
    if fp_cold is not None:
        cold_count, hot_count = fp_cold, fp_hot
    else:
        cm = getattr(layer, "_exl3_cold_mask_dec", None)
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
    force, slotf, budget = exllamav3_ext.xmoe_set_force_group, exllamav3_ext.xmoe_set_lock_slot, exllamav3_ext.xmoe_set_sm_budget
    dev = x2d.device
    side = _EXL3_SIDE_STREAMS.get(dev)
    if side is None:
        side = _EXL3_SIDE_STREAMS[dev] = torch.cuda.Stream(dev)
    side2 = _EXL3_SIDE_STREAMS.get(("hyb", dev))
    if side2 is None:
        side2 = _EXL3_SIDE_STREAMS[("hyb", dev)] = torch.cuda.Stream(dev)
    nsm = _EXL3_SIDE_STREAMS.get(("nsm", dev))
    if nsm is None:
        nsm = _EXL3_SIDE_STREAMS[("nsm", dev)] = torch.cuda.get_device_properties(dev).multi_processor_count
    main = torch.cuda.current_stream(dev)
    cpu_count, gpu_count = _hyb_split_counts(cold_count, x2d.shape[0])
    side.wait_stream(main)
    with torch.cuda.stream(side):
        rc = _CPU_RT.enqueue(side, layer._exl3_cpu_slot, xh, cpu_count, token_sorted, weight_sorted, out, limit)
    if rc == -2:
        main.wait_stream(side)
        return False
    if rc != 0:
        raise RuntimeError(f"EXL3 CPU host experts: enqueue failed ({rc}): {_CPU_RT.G.cpg_last_error().decode()}")
    logger.info_once("EXL3 CPU/PCIe hybrid ACTIVE for decode calls of >= %d tokens (%d SMs PCIe leg)" % (_CPU_HYB_MIN_T, _CPU_HYB_SMS))
    temps = layer._exl3_fused_temps
    conc = int(temps[0].shape[0]); g_cold = _CPU_HYB_SMS // 8; g_hot = conc - g_cold
    k = int(getattr(layer, "_exl3_k", 4)); ck = int(getattr(layer, "_exl3_cold_k", k))
    side2.wait_stream(main)
    with torch.cuda.stream(side2):
        lc = list(args)
        lc[2] = gpu_count
        lc[5:9] = [t[g_hot:] for t in temps]
        lc[10], lc[11], lc[12] = ck, ck, ck
        slotf(1); budget(_CPU_HYB_SMS); force(1)
        try:
            fn(*lc, n_active_host) if n_active_host is not None else fn(*lc)
        finally:
            force(0); budget(0); slotf(0)
    la = list(args)
    la[2] = hot_count
    la[5:9] = [t[:g_hot] for t in temps]
    budget(max(8, nsm - _CPU_RESERVE_SMS - _CPU_HYB_SMS))
    try:
        fn(*la, n_active_host) if n_active_host is not None else fn(*la)
    finally:
        budget(0)
    main.wait_stream(side)
    main.wait_stream(side2)
    return True


if _CPU_HYB:
    _hyb_orig_on_step = _HostExpertCache.on_step

    def _hyb_on_step(self):
        try:
            _hyb_poll()
        except Exception as exc:
            getattr(logger, "warning_once", logger.warning)("EXL3 CPU/PCIe hybrid: P table poll failed: %r", exc)
        return _hyb_orig_on_step(self)

    _HostExpertCache.on_step = _hyb_on_step
