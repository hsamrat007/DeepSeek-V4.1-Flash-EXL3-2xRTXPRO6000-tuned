"""Offline check of the DS41_LIVE_SD_FILE / DS41_SD_LONG_CTX scheduler hook (sitecustomize.py block) with a stub scheduler.
Run in the serving image: python3 test_live_sd.py <sitecustomize.py>"""
import os, sys, tempfile, time
src = open(sys.argv[1]).read()
blk = src[src.index("# ===== DS41_LIVE_SD_FILE"):]
f = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False); f.write(""); f.close()
os.environ.update(DS41_LIVE_SD_FILE=f.name, DS41_LIVE_SD_UPTO="8", DS41_SD_LONG_CTX="32000",
                  DS41_SD_LONG_TABLE="2:5,3:5,4:3,5:3,6:3,7:3,8:3")
from vllm.v1.core.sched import scheduler as M
seen = []
M.Scheduler.schedule = lambda self, *a, **k: seen.append(list(self.dynamic_sd_lookup[1:9])) or None
exec(compile(blk, "live_sd_block", "exec"), {"__name__": "live_sd_test"})


class R:
    def __init__(self, n): self.num_tokens = n


class S:
    pass


s = S(); boot = [0, 7, 7, 7, 7, 5, 5, 5, 5] + [3] * 24; s.dynamic_sd_lookup = list(boot); s.running = []
call = lambda: M.Scheduler.schedule(s)
call(); assert seen[-1] == boot[1:9], seen[-1]                                  # no requests: boot
s.running = [R(500)] * 4; call(); assert seen[-1] == boot[1:9]                   # short context
s.running = [R(46000)] * 4; call(); assert seen[-1] == [7, 5, 5, 3, 3, 3, 3, 3], seen[-1]   # long: table applied
s.running = [R(46000), R(1000)]; call(); assert seen[-1] == boot[1:9]           # avg 23.5K: short again
time.sleep(1.1); open(f.name, "w").write("4:5")                                 # live file override of the short table
for _ in range(70): call()
assert seen[-1] == [7, 7, 7, 5, 5, 5, 5, 5], seen[-1]
s.running = [R(40000)] * 3; call(); assert seen[-1] == [7, 5, 5, 3, 3, 3, 3, 3], seen[-1]   # long overrides
s.running = [R(100)] * 3; call(); assert seen[-1] == [7, 7, 7, 5, 5, 5, 5, 5], seen[-1]     # back to the overridden short
time.sleep(1.1); open(f.name, "w").write("reset")
for _ in range(70): call()
assert seen[-1] == boot[1:9], seen[-1]
print("LIVE_SD_TEST OK")
