"""Similarity alone against four checks on the same candidates. Candidates: nearest earlier request (insert always).
Then the learned verifier is calibrated and run inside a live cache that inserts on a miss.
Pass dataset names to run only those (results are merged into the CSV files)."""
from common import *; from scr.cache import simulate; from scr.metrics import rates, pick_tau, coverage_at
from scr.guard import conflict; from scr.verifier import features, fit, NAMES as FN
MODELS = ["minilm", "bge"]; USE = sys.argv[1:] or list(STREAMS); rows, live, coef, curves = [], [], [], []
for ds in USE:
    for m in MODELS:
        for sd in range(3):
            t, y, S, i = stream(ds, m, sd); o = np.arange(N); r = simulate(S, o, y, 9., "always"); b = r["best"]; b[0] = 0
            s, ok = r["score"].copy(), r["correct"]; s[0] = -1; new, old = t, t[b]
            ce = cross_score(list(zip(new, old))); g = np.array([conflict(a, c) for a, c in zip(new, old)])
            X = features(new, old, s, ce); C, T = slice(1, CAL), slice(CAL, N); clf = fit(X[C], ok[C]); clf0 = fit(X[C][:, :1], ok[C]); clfg = fit(X[C][:, [0, 2, 3, 4, 5, 6, 7, 8]], ok[C])
            sc = {"similarity": s, "cross-encoder": ce, "similarity + guard": np.where(g, -np.inf, s), "learned, no cross-encoder": clfg.predict_proba(X[:, [0, 2, 3, 4, 5, 6, 7, 8]])[:, 1], "learned verifier": clf.predict_proba(X)[:, 1]}
            for k, v in sc.items():
                rows.append(dict(ds=ds, model=m, seed=sd, scorer=k, **{f"h@{int(q*100)}": coverage_at(v[T], ok[T], q) for q in (.01, .02, .05, .10)}))
                if sd == 0 and m == "minilm":
                    u = np.argsort(-v[T], kind="stable"); w = np.cumsum(~ok[T][u]) / np.arange(1, N - CAL + 1); curves += [dict(ds=ds, scorer=k, h=(j + 1) / (N - CAL), w=w[j]) for j in range(39, N - CAL, 40) if np.isfinite(v[T][u[j]])]
            coef.append(dict(ds=ds, model=m, seed=sd, **dict(zip(FN, clf[-1].coef_[0]))))
            if m == "minilm":  # live cache, insert on miss, 5% target on w
                def run(accept, lo, hi):
                    ent = []; H = np.zeros(N, bool); K = np.zeros(N, bool)
                    for q in range(lo, hi):
                        if ent:
                            e = np.array(ent); j = e[S[q, e].argmax()]
                            if accept(q, j): H[q] = True; K[q] = y[j] == y[q]
                        if not H[q]: ent.append(q)
                    return H, K
                memo = {}
                def score(q, j):
                    if (q, j) not in memo:
                        if S[q, j] < .5: memo[q, j] = 0.
                        else: memo[q, j] = clf.predict_proba(features([t[q]], [t[j]], [S[q, j]], cross_score([(t[q], t[j])])))[0, 1]
                    return memo[q, j]
                def choose(fn, grid):
                    st = {p: rates(*run(lambda q, j: fn(q, j) >= p, 0, CAL)) for p in grid}
                    return pick_tau(grid, st, .05)
                for nm, fn, grid in (("similarity", lambda q, j: S[q, j], [round(x, 2) for x in np.arange(.72, .995, .02)]), ("learned verifier", score, [.7, .8, .85, .9, .925, .95, .97, .98, .99])):
                    p = choose(fn, grid); H, K = run(lambda q, j: fn(q, j) >= p, 0, N) if p is not None else (np.zeros(N, bool),) * 2
                    live.append(dict(ds=ds, seed=sd, scorer=nm, cut=p, **rates(H[CAL:], K[CAL:])))
            print(ds, m, sd, flush=True)
for name, x in (("verifiers", rows), ("live_cache", live), ("verifier_coefficients", coef), ("verifier_curves", curves)):
    p = RES / f"{name}.csv"; new = pd.DataFrame(x); old = pd.read_csv(p) if p.exists() else new.iloc[:0]
    pd.concat([old[~old.ds.isin(USE)], new]).sort_values("ds", kind="stable").to_csv(p, index=False)
