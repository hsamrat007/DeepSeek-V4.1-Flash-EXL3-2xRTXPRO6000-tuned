#!/usr/bin/env python3
"""Concurrency sweep against the local vLLM server: N simultaneous streaming requests, distinct prompts,
temperature 0, ignore_eos, fixed max_tokens. Per stream decode tok/s = (tokens-1)/(t_last-t_first); aggregate = sum.
Env: API_KEY, PORT (8000), MODEL (deepseek-v4.1-flash). Args: levels (comma list), max_tokens, repeats, ctx_reps."""
import json, os, sys, threading, time, subprocess, urllib.request

PORT = os.environ.get("PORT", "8000"); MODEL = os.environ.get("MODEL", "deepseek-v4.1-flash"); KEY = os.environ["API_KEY"]
LEVELS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "1,2,4,8,12").split(",")]
MAXTOK = int(sys.argv[2]) if len(sys.argv) > 2 else 512
REPEATS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
CTX_REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 0   # filler paragraphs prepended (~20 tokens each)

TASKS = ["a thread-safe LRU cache with TTL in Rust", "a JSON parser in C", "a playable Tetris in Python with pygame",
         "a Redis-compatible RESP protocol parser in Go", "a B-tree with insert/delete in C++", "an HTTP/1.1 server in Zig",
         "a regex engine (Thompson NFA) in Python", "a SQLite-backed todo REST API in TypeScript (Express)",
         "a ray tracer writing PPM output in C", "a rate limiter (token bucket + sliding window) in Java",
         "a Markdown-to-HTML converter in Python", "a consistent-hashing ring with virtual nodes in Go",
         "a priority-queue based Dijkstra with tests in Rust", "a tiny Lisp interpreter in JavaScript",
         "a CSV streaming parser with quoting rules in C#", "a websocket chat server in Python asyncio"]
FILLER = "Context note: the service handles billing, logistics and inventory across regions with strict latency budgets. "

def prompt(i):
    t = TASKS[i % len(TASKS)] + ("" if i < len(TASKS) else f" (variant {i // len(TASKS)})")
    return (FILLER * CTX_REPS) + f"Write {t}. Output only the code, complete and well commented."

def stream(i, out):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt(i)}], "max_tokens": MAXTOK, "temperature": 0,
            "ignore_eos": True, "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; usage = {}
    with urllib.request.urlopen(r, timeout=1800) as f:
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
    n = usage.get("completion_tokens", 0)
    out[i] = dict(n=n, ttft=(first - t0) if first else None, dec=(n - 1) / (last - first) if first and last and last > first else 0.0,
                  t0=t0, tend=last or time.perf_counter(), ptok=usage.get("prompt_tokens", 0))

def gpu_sampler(stop, samples):
    while not stop.is_set():
        try:
            o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5).stdout.split()
            samples.append([int(x) for x in o])
        except Exception:
            pass
        time.sleep(0.5)

print(f"levels={LEVELS} max_tokens={MAXTOK} repeats={REPEATS} ctx_reps={CTX_REPS}", flush=True)
# warm the prefix cache for every prompt used, so repeats measure decode, not prefill
for i in range(max(LEVELS)):
    o = {}; stream(i, o)
print(f"{'conc':>4} {'agg_dec_tok/s':>13} {'per_stream':>10} {'wall_tok/s':>10} {'ttft_med_s':>10} {'prompt_tok':>10} {'gpu_util%':>9}", flush=True)
for n in LEVELS:
    aggs, pers, walls, ttfts, utils = [], [], [], [], []
    for rep in range(REPEATS):
        out = {}; stop = threading.Event(); samples = []
        sm = threading.Thread(target=gpu_sampler, args=(stop, samples)); sm.start()
        th = [threading.Thread(target=stream, args=(i, out)) for i in range(n)]
        for t in th: t.start()
        for t in th: t.join()
        stop.set(); sm.join()
        res = [out[i] for i in range(n)]
        aggs.append(sum(r["dec"] for r in res)); pers.append(sum(r["dec"] for r in res) / n)
        walls.append(sum(r["n"] for r in res) / (max(r["tend"] for r in res) - min(r["t0"] for r in res)))
        ttfts.append(sorted(r["ttft"] for r in res)[n // 2])
        if samples: utils.append(sum(sum(s) / len(s) for s in samples) / len(samples))
    m = lambda xs: sum(xs) / len(xs)
    print(f"{n:>4} {m(aggs):>13.1f} {m(pers):>10.1f} {m(walls):>10.1f} {m(ttfts):>10.2f} {res[0]['ptok']:>10} {m(utils) if utils else 0:>9.0f}", flush=True)
