#!/usr/bin/env python3
"""N concurrent streaming code-writing requests (temperature 0, ignore_eos). Touches <flag> once every stream has produced
its first token, prints aggregate decode tok/s at the end. Env: API_KEY, PORT, MODEL. Args: N max_tokens flag_path"""
import json, os, sys, threading, time, urllib.request

N = int(sys.argv[1]); MAXTOK = int(sys.argv[2]); FLAG = sys.argv[3]
PORT = os.environ.get("PORT", "8000"); MODEL = os.environ.get("MODEL", "deepseek-v4.1-flash"); KEY = os.environ["API_KEY"]
TASKS = ["a thread-safe LRU cache with TTL in Rust", "a JSON parser in C", "a playable Tetris in Python with pygame",
         "a Redis-compatible RESP protocol parser in Go", "a B-tree with insert/delete in C++", "an HTTP/1.1 server in Zig",
         "a regex engine (Thompson NFA) in Python", "a SQLite-backed todo REST API in TypeScript (Express)",
         "a ray tracer writing PPM output in C", "a rate limiter (token bucket + sliding window) in Java",
         "a Markdown-to-HTML converter in Python", "a consistent-hashing ring with virtual nodes in Go",
         "a priority-queue based Dijkstra with tests in Rust", "a tiny Lisp interpreter in JavaScript",
         "a CSV streaming parser with quoting rules in C#", "a websocket chat server in Python asyncio"]
started = [0]; lock = threading.Lock(); res = {}


def run(i):
    t = TASKS[i % len(TASKS)] + ("" if i < len(TASKS) else f" (variant {i // len(TASKS)})")
    body = {"model": MODEL, "messages": [{"role": "user", "content": f"Write {t}. Output only the code, complete and well commented."}],
            "max_tokens": MAXTOK, "temperature": 0, "ignore_eos": True, "reasoning_effort": "none", "stream": True,
            "stream_options": {"include_usage": True}}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    first = last = None; n = 0
    with urllib.request.urlopen(r, timeout=1800) as f:
        for raw in f:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                n = d["usage"].get("completion_tokens", 0)
            ch = d.get("choices") or []
            if ch and ((ch[0].get("delta") or {}).get("content") or (ch[0].get("delta") or {}).get("reasoning_content")):
                now = time.perf_counter()
                if first is None:
                    first = now
                    with lock:
                        started[0] += 1
                        if started[0] == N:
                            open(FLAG, "w").close()
                last = now
    res[i] = (n - 1) / (last - first) if first and last and last > first else 0.0


th = [threading.Thread(target=run, args=(i,)) for i in range(N)]
for t in th: t.start()
for t in th: t.join()
print(f"streams {N}: aggregate decode {sum(res.values()):.1f} tok/s, per stream {sum(res.values()) / N:.1f}")
