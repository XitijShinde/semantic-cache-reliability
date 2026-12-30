"""h: hits / requests.  e: wrong hits / requests.  w: wrong hits / hits.  e = h * w."""
import numpy as np
from scipy.stats import beta
def rates(hit, correct):
    hit, correct = np.asarray(hit, bool), np.asarray(correct, bool); n, k = len(hit), int(hit.sum()); bad = int((hit & ~correct).sum())
    return {"n": n, "hits": k, "wrong": bad, "h": k / n, "e": bad / n, "w": bad / k if k else np.nan}
def ucb(bad, k, conf=0.95):
    """One-sided Clopper-Pearson upper bound."""
    return 1.0 if k == 0 or bad >= k else float(beta.ppf(conf, bad + 1, k - bad))
def coverage_at(score, correct, target):
    """Largest hit rate whose wrong-hit share is at most target when candidates are accepted by descending score (oracle threshold).
    A score of -inf marks a candidate that was rejected outright and can never be a hit."""
    score, correct = np.asarray(score), np.asarray(correct); o = np.argsort(-score, kind="stable"); s = score[o]
    k = np.arange(1, len(o) + 1); w = np.cumsum(~correct[o]) / k; end = np.r_[s[1:] != s[:-1], True]; ok = np.where((w <= target) & end & np.isfinite(s))[0]
    return 0.0 if len(ok) == 0 else (ok[-1] + 1) / len(o)
def pick_tau(grid, stats, target, measure="w", bound=True):
    """Loosest threshold that meets the target on calibration data. stats[tau] = rates(...).
    bound: the 95% upper bound must meet it, Bonferroni-corrected for the number of thresholds tried. Otherwise the point estimate must."""
    best = None
    for t in grid:
        r = stats[t]; d = r["hits"] if measure == "w" else r["n"]
        if r["hits"] == 0: continue
        v = ucb(r["wrong"], d, 1 - .05 / len(grid)) if bound else r["wrong"] / d
        if v <= target and (best is None or t < best): best = t
    return best
