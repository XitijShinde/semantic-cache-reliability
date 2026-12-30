"""240 hand-written pairs. The threshold is the one that gives a 5% wrong-hit share on BANKING77 (test part, insert always, seed 0)."""
from common import *; from scr.guard import flags, conflict
from scr.cache import simulate; from scr.verifier import features, fit
from sklearn.metrics import roc_auc_score
d = testsuite(); y = d.same_answer.to_numpy().astype(bool); rows, S_ = [], {}
ce = cross_score(list(zip(d.new_query, d.cached_query))); g = np.array([conflict(a, b) for a, b in zip(d.new_query, d.cached_query)])
summ = []
for m in NAMES:
    s = (embed(m, d.cached_query) * embed(m, d.new_query)).sum(1); d[f"sim_{m}"] = s.round(4)
    t, yy, S, _ = stream("banking", m, 0); r = simulate(S, np.arange(N), yy, 9., "always"); sc, ok = r["score"][CAL:], r["correct"][CAL:]; o = np.argsort(-sc); w = np.cumsum(~ok[o]) / np.arange(1, len(o) + 1); tau = float(sc[o][np.where(w <= .05)[0][-1]])
    for c, k in d.groupby("category").groups.items():
        summ.append(dict(model=m, category=c, same=int(y[k[0]]), tau=tau, mean_sim=s[k].mean(), hit_rate=(s[k] >= tau).mean(), hit_rate_guard=((s[k] >= tau) & ~g[k]).mean()))
    en = ~d.category.str.startswith("hinglish"); rows.append(dict(model=m, tau=tau, auc_english=roc_auc_score(y[en], s[en]), auc_hinglish=roc_auc_score(y[~en], s[~en])))
    if m == "minilm":
        b = simulate(S, np.arange(N), yy, 9., "always"); j = b["best"]; clf = fit(features(t[1:CAL], t[j[1:CAL]], b["score"][1:CAL], cross_score(list(zip(t[1:CAL], t[j[1:CAL]])))), b["correct"][1:CAL])
        p = clf.predict_proba(features(d.new_query, d.cached_query, s, ce))[:, 1]; d["p_learned"] = p.round(4)
rows += [dict(model="cross-encoder", auc_english=roc_auc_score(y[en], ce[en]), auc_hinglish=roc_auc_score(y[~en], ce[~en])), dict(model="learned verifier (MiniLM)", auc_english=roc_auc_score(y[en], p[en]), auc_hinglish=roc_auc_score(y[~en], p[~en]))]
d["cross_encoder"] = ce.round(3); d["guard_rejects"] = g.astype(int); d.to_csv(RES / "testsuite_pairs.csv", index=False)
pd.DataFrame(summ).to_csv(RES / "testsuite_by_category.csv", index=False); pd.DataFrame(rows).to_csv(RES / "testsuite_auc.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())
