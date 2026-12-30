"""Milliseconds per request, one request at a time, CPU only."""
from common import *; import time, platform, os
from scr.guard import conflict; from scr.verifier import features
t = banking()[0]; rng = np.random.default_rng(0); q = t[rng.permutation(len(t))[:300]]; rows = []
def bench(name, f, items):
    for x in items[:20]: f(x)
    a = []
    for x in items: s = time.perf_counter(); f(x); a.append((time.perf_counter() - s) * 1e3)
    rows.append(dict(step=name, p50=np.percentile(a, 50), p95=np.percentile(a, 95)))
for m in NAMES: bench("embed " + NAMES[m], lambda x: embed(m, [x], cache=False), q)
V = np.random.default_rng(0).normal(size=(100000, 384)).astype("f4")
for n in (1000, 10000, 100000): bench(f"search {n} entries", lambda x: (V[:n] @ V[0]).argmax(), q)
bench("guard", lambda x: conflict(x, q[0]), q); bench("cross-encoder", lambda x: cross_score([(x, q[0])]), q)
r = pd.DataFrame(rows); r.to_csv(RES / "latency.csv", index=False); print(r.round(3).to_string()); print(platform.machine(), os.cpu_count(), "cores")
