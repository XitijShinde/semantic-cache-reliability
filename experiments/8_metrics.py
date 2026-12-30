"""ROC-AUC, precision, recall and F1 for each dataset and encoder. Candidates: nearest earlier request (always, fresh answer), test part.
Recall is right hits divided by requests for which some earlier request had the same answer."""
from common import *; from scr.cache import simulate; from sklearn.metrics import roc_auc_score
rows = []
for ds in STREAMS:
    for m in NAMES:
        for sd in SEEDS:
            t, y, S, _ = stream(ds, m, sd); r = simulate(S, np.arange(N), y, 9., "always"); s, ok = r["score"][CAL:], r["correct"][CAL:]
            seen, can = set(), np.zeros(N, bool)
            for i, k in enumerate(y): can[i] = k in seen; seen.add(k)
            A = can[CAL:].sum(); o = np.argsort(-s, kind="stable"); k = np.arange(1, len(o) + 1); right = np.cumsum(ok[o]); P = right / k; R = right / A; F = 2 * P * R / np.maximum(P + R, 1e-12)
            row = dict(ds=ds, model=m, seed=sd, answerable=A / len(s), auc=roc_auc_score(ok, s)); g = np.where(P >= .95)[0]
            for nm, j in (("w5", g[-1] if len(g) else None), ("f1", int(F.argmax()))):
                row |= {f"{nm}_{a}": (np.nan if j is None else float(b[j])) for a, b in (("tau", s[o]), ("h", k / len(o)), ("precision", P), ("recall", R), ("f1", F))}
            rows.append(row)
r = pd.DataFrame(rows); r.to_csv(RES / "metrics.csv", index=False); print(r.groupby(["ds", "model"], sort=False).mean().drop(columns="seed").round(3).to_string()); print(r.groupby(["ds", "model"]).std().max().round(3).to_string())
