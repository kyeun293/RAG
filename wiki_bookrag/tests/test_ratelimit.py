"""python tests/test_ratelimit.py  - limiter blocks when the window is full (1 s window, fast test)."""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import llm  # noqa: E402

# token limit: 3 calls x 40 tokens fit in 100/window, the 3rd must wait
lim = llm.RateLimiter(rpm=None, tpm=100, window=1.0)
t0 = time.monotonic()
for _ in range(5):
    lim.acquire(40)                          # 2 fit per window -> 5 calls need ~2 extra windows
dt = time.monotonic() - t0
assert 1.9 <= dt <= 3.5, dt

# request limit
lim = llm.RateLimiter(rpm=3, tpm=None, window=1.0)
t0 = time.monotonic()
for _ in range(7):
    lim.acquire(1)
dt = time.monotonic() - t0
assert 1.9 <= dt <= 3.5, dt

# many threads share one limiter: never more than rpm events inside any window
lim, stamps = llm.RateLimiter(rpm=4, tpm=None, window=0.5), []
def worker():
    for _ in range(3):
        lim.acquire(1)
        stamps.append(time.monotonic())
ts = [threading.Thread(target=worker) for _ in range(4)]
[t.start() for t in ts]; [t.join() for t in ts]
stamps.sort()
assert all(stamps[i + 4] - stamps[i] >= 0.45 for i in range(len(stamps) - 4)), stamps

# single request larger than the whole budget must not deadlock
lim = llm.RateLimiter(rpm=None, tpm=10, window=1.0)
lim.acquire(500)
print("ratelimit ok")
