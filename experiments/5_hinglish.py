"""Hinglish-TOP: the cache holds English requests, the user asks in Hindi-English. A hit is right when the parses are equal
(same intent, same slot values, stop words outside slots ignored)."""
from common import *; from scr.metrics import coverage_at, rates
import re
d = hinglish(); key = lambda p: re.match(r"\[(\S+)", p).group(1) + "#" + "|".join(sorted(norm(x.lower()) for x in re.findall(r"\[(SL:[^\[\]]+)\]", p)))
d["k"] = d.en_parse.map(key); d["u"] = d.en_query.str.lower().map(norm); c = d.drop_duplicates("u").reset_index(drop=True); hi = d.drop_duplicates("cs_query").reset_index(drop=True)
rng = np.random.default_rng(0); inside = rng.random(len(c)) < .5  # half of the English requests are cached, so half of the queries have no exact source in the cache
C = c[inside].reset_index(drop=True); keys = set(C.k); rows, cur = [], []
print(len(c), len(C), len(hi), "answerable", hi.k.isin(keys).mean())
for m in NAMES:
    V = embed(m, C.en_query)
    for lang, col, frame in (("Hinglish", "cs_query", hi), ("English, reworded source", None, None)):
        if col is None: continue
        Q = embed(m, frame[col]); S = Q @ V.T; b = S.argmax(1); s = S.max(1); ok = (C.k.to_numpy()[b] == frame.k.to_numpy()); an = frame.k.isin(keys).to_numpy()
        rows.append(dict(model=m, queries=len(frame), entries=len(C), answerable=an.mean(), top1_on_answerable=ok[an].mean(), **{f"h@{int(q*100)}": coverage_at(s, ok, q) for q in (.05, .10, .20)}))
    for tau in GRID[m]: cur.append(dict(model=m, tau=tau, **rates(s >= tau, ok)))
r = pd.DataFrame(rows); r.to_csv(RES / "hinglish.csv", index=False); pd.DataFrame(cur).to_csv(RES / "hinglish_curve.csv", index=False); print(r.round(3).to_string())
