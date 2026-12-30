"""Smaller summaries quoted in the paper: what the guard throws away, pooled text-suite rates, AUC intervals, hit rates on HWU64 at looser targets."""
from common import *; from scr.cache import simulate; from scr.guard import conflict, flags; from sklearn.metrics import roc_auc_score
from scipy.stats import beta
TAU = {"minilm": .85, "bge": .92}; rows = []
for ds in STREAMS:
    for m, tau in TAU.items():
        for sd in range(3):
            t, y, S, _ = stream(ds, m, sd); r = simulate(S, np.arange(N), y, tau, "always"); k = np.where(r["hit"])[0]; k = k[k >= CAL]
            g = np.array([conflict(t[q], t[r["best"][q]]) for q in k]); ok = r["correct"][k]
            rows.append(dict(ds=ds, model=m, tau=tau, seed=sd, hits=len(k), wrong=int((~ok).sum()), rejects_right=g[ok].mean(), rejects_wrong=g[~ok].mean(), w_before=(~ok).mean(), w_after=(~ok[~g]).mean()))
r = pd.DataFrame(rows); r.to_csv(RES / "guard_on_streams.csv", index=False); print(r.groupby(["ds", "model"])[["rejects_right", "rejects_wrong", "w_before", "w_after"]].mean().round(3).to_string())
d = pd.read_csv(RES / "testsuite_pairs.csv"); T = pd.read_csv(RES / "testsuite_auc.csv").set_index("model").tau; y = d.same_answer == 1; hi = d.category.str.startswith("hinglish"); rng = np.random.default_rng(0); out = []
ci = lambda k, n: (0 if k == 0 else beta.ppf(.025, k, n - k + 1), 1 if k == n else beta.ppf(.975, k + 1, n - k))
for m in [*NAMES, "cross_encoder", "p_learned"]:
    s = d[f"sim_{m}"] if m in NAMES else d[m]
    for lang, u in (("English", ~hi), ("Hinglish", hi)):
        a, b = np.where(u & y)[0], np.where(u & ~y)[0]; v = s.to_numpy(); bs = [roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[v[rng.choice(a, len(a))], v[rng.choice(b, len(b))]]) for _ in range(2000)]
        x = dict(model=m, language=lang, auc=roc_auc_score(y[u], s[u]), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5))
        if m in NAMES:
            for nm, q in (("right", a), ("wrong", b)):
                h = v[q] >= T[m]; x |= {f"hit_{nm}": h.mean(), f"n_{nm}": len(q)}; x[f"hit_{nm}_lo"], x[f"hit_{nm}_hi"] = ci(h.sum(), len(q)); x[f"hit_{nm}_guard"] = (h & (d.guard_rejects.to_numpy()[q] == 0)).mean()
        out.append(x)
o = pd.DataFrame(out); o.to_csv(RES / "testsuite_pooled.csv", index=False); print(o.round(3).to_string())
c = pd.read_csv(RES / "verifier_curves.csv"); c = c[c.ds == "hwu"]; print({(s, t): round(g[g.w <= t].h.max(), 3) for s, g in c.groupby("scorer") for t in (.2, .3, .4)})
