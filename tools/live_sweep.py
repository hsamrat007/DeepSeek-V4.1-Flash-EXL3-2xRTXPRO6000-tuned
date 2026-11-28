#!/usr/bin/env python3
"""Low-batch A/B driver for the live knobs (DS41_LIVE_SD_FILE / DS41_N216_ALPHA_FILE): for each config, write the override
files, wait until the server logs the change, then for each level b run R rounds of b concurrent streaming requests (distinct
code prompts, rotating per round so 1 stream sees R different prompts; same prompts for every config), temperature 0,
ignore_eos. Per stream decode tok/s = (tokens - 1) / (t_last - t_first); a round's aggregate = the sum over its streams.
Usage: live_sweep.py <out.json> <levels> <rounds> <max_tokens> '<config json list: [{"name":..,"sd":"1:7,2:5","alpha":"1:0.1"}]>'"""
import json, os, subprocess, sys, threading, time, urllib.request

OUT, LEVELS, ROUNDS, MAXTOK, CFGS = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3]), int(sys.argv[4]), json.loads(sys.argv[5])
KEY = os.environ["API_KEY"]; PORT = os.environ.get("PORT", "8000")
# the host side of the container's /root/.cache (serve.sh mounts CACHE_DIR there)
SD = os.path.join(os.environ["CACHE_DIR"], "ds41_sd_override.txt"); AL = os.path.join(os.environ["CACHE_DIR"], "ds41_n216_alpha.txt")
TASKS = ["a thread-safe LRU cache with TTL in Rust", "a JSON parser in C", "a playable Tetris in Python with pygame",
         "a Redis-compatible RESP protocol parser in Go", "a B-tree with insert/delete in C++", "an HTTP/1.1 server in Zig",
         "a regex engine (Thompson NFA) in Python", "a SQLite-backed todo REST API in TypeScript (Express)",
         "a ray tracer writing PPM output in C", "a rate limiter (token bucket + sliding window) in Java",
         "a Markdown-to-HTML converter in Python", "a consistent-hashing ring with virtual nodes in Go",
         "a priority-queue based Dijkstra with tests in Rust", "a tiny Lisp interpreter in JavaScript",
         "a CSV streaming parser with quoting rules in C#", "a websocket chat server in Python asyncio"]


def stream(i, out):
    body = {"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": f"Write {TASKS[i % 16]}. Output only the code, complete and well commented."}],
            "max_tokens": MAXTOK, "temperature": 0, "ignore_eos": True, "reasoning_effort": "none", "stream": True,
            "stream_options": {"include_usage": True}}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    ts = []; ntok = 0
    with urllib.request.urlopen(r, timeout=600) as f:
        for line in f:
            if line.startswith(b"data: {"):
                d = json.loads(line[6:])
                if d.get("choices") and d["choices"][0].get("delta", {}).get("content"):
                    ts.append(time.perf_counter())
                if d.get("usage"):
                    ntok = int(d["usage"].get("completion_tokens", 0))
    # SSE chunks carry several tokens each with speculative decoding: count tokens from usage, time from first to last chunk
    out[i] = (ntok, ts[0], ts[-1]) if len(ts) > 1 and ntok > 1 else (0, 0, 1)


def level(b, rnd):
    out = {}
    th = [threading.Thread(target=stream, args=((rnd * b + j) % 16 + (0 if b > 0 else 0), out)) for j in range(b)]
    for t in th: t.start()
    for t in th: t.join()
    return sum((n - 1) / (t1 - t0) for n, t0, t1 in out.values() if n > 1)   # n - 1: the first chunk holds >= 1 token


def journal_since(t):
    return subprocess.run(["sudo", "journalctl", "-u", os.environ.get("UNIT", "deepseek-v41-exl3.service"), "--since", t, "-o", "cat", "--no-pager"],
                          capture_output=True, text=True).stdout


res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for c in CFGS:
    t_mark = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - 1))
    open(SD, "w").write(c.get("sd", "reset")); open(AL, "w").write(c.get("alpha", "reset"))
    ok_sd = ok_al = False
    for _ in range(40):                                   # nudge the scheduler / mask path until both changes are logged
        level(1, 0) if False else stream(0, {})
        j = journal_since(t_mark)
        ok_sd = ok_sd or "[ds41-live-sd]" in j
        ok_al = ok_al or "live alpha B" in j
        if ok_sd and ok_al:
            break
    r = {"applied": [ok_sd, ok_al]}
    for b in LEVELS:
        vals = [level(b, rnd) for rnd in range(ROUNDS)]
        r[str(b)] = sum(vals) / len(vals)
    res[c["name"]] = {"cfg": c, **r}
    print(f"{c['name']:16s} sd={c.get('sd', 'reset'):18s} alpha={c.get('alpha', 'reset'):22s} applied={ok_sd},{ok_al} | "
          + " | ".join(f"{b}: {r[str(b)]:7.1f}" for b in LEVELS), flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
print("LIVE_DONE")
