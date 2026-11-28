#!/usr/bin/env python3
"""Context-length speed suite against the local vLLM server.

For each context length L and concurrency C (C distinct prompts, each a different slice of real source code):
  pass 1 (prefill): every prompt starts with a fresh nonce (no prefix-cache hit), max_tokens=1 -> TTFT, aggregate prefill tok/s
  pass 2 (decode):  the same prompts again (prefix-cached), max_tokens=MAXTOK, ignore_eos -> per-stream and aggregate decode tok/s
Peak GPU memory is sampled through the whole run.
Env: API_KEY, PORT (8000), MODEL (deepseek-v4.1-flash).
Args: lengths (comma, tokens), concs (comma), max_tokens, src_dir, kv_budget_tokens (skip L*C above it)."""
import glob, json, os, random, subprocess, sys, threading, time, urllib.request

PORT = os.environ.get("PORT", "8000"); MODEL = os.environ.get("MODEL", "deepseek-v4.1-flash"); KEY = os.environ["API_KEY"]
LENS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "2000,16000,64000,128000").split(",")]
CONCS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,4,8").split(",")]
MAXTOK = int(sys.argv[3]) if len(sys.argv) > 3 else 256
SRC = sys.argv[4] if len(sys.argv) > 4 else os.environ.get("RECIPE", ".")   # any folder of source code (default: $RECIPE)
KV_BUDGET = int(sys.argv[5]) if len(sys.argv) > 5 else 900_000
URL = f"http://127.0.0.1:{PORT}"
H = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
TASK = ("\n\nAbove is source code from one repository. Pick the most important file, explain what it does, then write a "
        "complete pytest test suite for it. Output the explanation followed by the code.")


def post(path, body, timeout=1800):
    r = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers=H)
    return urllib.request.urlopen(r, timeout=timeout)


def corpus():
    exts = (".py", ".cu", ".cuh", ".cpp", ".h", ".md", ".sh", ".diff")
    files = sorted(f for f in glob.glob(SRC + "/**/*", recursive=True)
                   if f.endswith(exts) and os.path.isfile(f) and os.path.getsize(f) < 400_000)
    parts = []
    for f in files:
        try:
            parts.append(f"\n### file: {os.path.relpath(f, SRC)}\n" + open(f, errors="replace").read())
        except Exception:
            pass
    # strip DeepSeek special-token markers (fullwidth bars) so the strict encoder never sees special-token text
    return "".join(parts).replace("\uff5c", "|").replace("\u2581", "_")


def ntok(text):
    try:
        with post("/tokenize", {"model": MODEL, "prompt": text}, timeout=120) as f:
            return int(json.load(f)["count"])
    except Exception:
        return None


CORPUS = corpus()
cal = CORPUS[:200_000]
n = ntok(cal)
CPT = (len(cal) / n) if n else 3.3   # chars per token
print(f"corpus {len(CORPUS)/1e6:.2f} M chars, {CPT:.2f} chars/token (tokenize {'ok' if n else 'unavailable'})", flush=True)


def make_prompt(L, j, nonce):
    nch = int(L * CPT)
    off = (j * 997_331) % max(1, len(CORPUS) - nch) if len(CORPUS) > nch else 0
    body = (CORPUS * (1 + nch // max(1, len(CORPUS))))[off:off + nch]
    return f"Session {nonce}.\n" + body + TASK


def stream(prompt, maxtok, out, key):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": maxtok, "temperature": 0,
            "ignore_eos": True, "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter(); first = last = None; usage = {}; err = None
    try:
        with post("/v1/chat/completions", body) as f:
            for raw in f:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("usage"):
                    usage = d["usage"]
                ch = d.get("choices") or []
                if ch and ((ch[0].get("delta") or {}).get("content") or (ch[0].get("delta") or {}).get("reasoning_content")):
                    now = time.perf_counter(); first = first or now; last = now
    except Exception as ex:
        err = repr(ex)[:200]
    k = usage.get("completion_tokens", 0)
    out[key] = dict(n=k, ttft=(first - t0) if first else None, t0=t0, tfirst=first, tend=last or time.perf_counter(),
                    dec=(k - 1) / (last - first) if first and last and last > first and k > 1 else 0.0,
                    ptok=usage.get("prompt_tokens", 0), err=err)


def run(prompts, maxtok):
    out = {}
    th = [threading.Thread(target=stream, args=(p, maxtok, out, j)) for j, p in enumerate(prompts)]
    for t in th: t.start()
    for t in th: t.join()
    return [out[j] for j in range(len(prompts))]


PEAK = [0, 0]; STOP = threading.Event()


def mem_sampler():
    while not STOP.is_set():
        try:
            o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5).stdout.split()
            for i, v in enumerate(o[:2]):
                PEAK[i] = max(PEAK[i], int(v))
        except Exception:
            pass
        time.sleep(0.25)


threading.Thread(target=mem_sampler, daemon=True).start()
print(f"lengths={LENS} concs={CONCS} max_tokens={MAXTOK}", flush=True)
print(f"{'ctx':>7} {'conc':>4} {'prompt_tok':>10} {'ttft_s':>7} {'prefill_tok/s':>13} {'dec_agg':>8} {'dec_per':>8} "
      f"{'wall_tok/s':>10} {'peakMiB':>8} {'err':>3}", flush=True)
for L in LENS:
    for C in CONCS:
        if L * C > KV_BUDGET:
            continue
        PEAK[0] = PEAK[1] = 0
        nonce = "%08x" % random.getrandbits(32)
        prompts = [make_prompt(L, j, f"{nonce}-{j}") for j in range(C)]
        a = run(prompts, 1)                       # pass 1: uncached prefill
        t_first = [r["tfirst"] for r in a if r["tfirst"]]
        pf_wall = (max(t_first) - min(r["t0"] for r in a)) if t_first else 0
        pf = sum(r["ptok"] for r in a) / pf_wall if pf_wall > 0 else 0
        ttft = sorted(r["ttft"] or 0 for r in a)[C // 2]
        b = run(prompts, MAXTOK)                  # pass 2: cached, decode
        agg = sum(r["dec"] for r in b)
        wall = sum(r["n"] for r in b) / (max(r["tend"] for r in b) - min(r["t0"] for r in b))
        errs = sum(1 for r in a + b if r["err"])
        print(f"{L:>7} {C:>4} {a[0]['ptok']:>10} {ttft:>7.2f} {pf:>13.0f} {agg:>8.1f} {agg / C:>8.1f} {wall:>10.1f} "
              f"{max(PEAK):>8} {errs:>3}", flush=True)
        if errs:
            print("   errors:", [r["err"] for r in a + b if r["err"]][:2], flush=True)
STOP.set()
print("DONE", flush=True)
