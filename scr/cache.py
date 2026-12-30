"""Semantic cache: a small usable class, and a fast simulator used for the experiments."""
import numpy as np
from numba import njit

class SemanticCache:
    """encode(texts) -> unit vectors. verify(new, cached) -> bool runs only on candidates above the threshold."""
    def __init__(self, encode, tau, verify=None, insert="miss"):
        self.encode, self.tau, self.verify, self.insert = encode, tau, verify, insert
        self.q, self.a, self.V = [], [], None
    def get(self, query, answer_fn):
        v = self.encode([query])[0]; hit = False
        if self.q:
            s = self.V @ v; j = int(s.argmax()); hit = s[j] >= self.tau and (self.verify is None or self.verify(query, self.q[j]))
        ans = self.a[j] if hit else answer_fn(query)
        if self.insert in ("always", "inherit") or not hit:
            self.q.append(query); self.a.append(answer_fn(query) if hit and self.insert == "always" else ans); self.V = v[None] if self.V is None else np.vstack([self.V, v])
        return ans, hit

@njit(cache=True)
def _sim(S, order, lab, tau, policy):
    n = len(order); best = np.full(n, -1); src = np.full(n, -1); score = np.full(n, -2.0); hit = np.zeros(n, np.bool_); ent = np.empty(n, np.int64); own = np.empty(n, np.int64); m = 0
    for i in range(n):
        q = order[i]; b = -1; bs = -2.0
        for k in range(m):
            s = S[q, ent[k]]
            if s > bs: bs = s; b = k
        if b >= 0: best[i] = ent[b]; src[i] = own[b]
        score[i] = bs; hit[i] = b >= 0 and bs >= tau
        if policy in (0, 3) or not hit[i] or (policy == 2 and lab[own[b]] != lab[q]):
            ent[m] = q; own[m] = own[b] if policy == 3 and hit[i] else q; m += 1
    return best, src, score, hit, m

POLICY = {"always": 0, "miss": 1, "feedback": 2, "inherit": 3}
def simulate(S, order, lab, tau, policy="miss"):
    """Replay a stream. S[i, j] is the similarity of requests i and j.
    always:   store every request with its own correct answer (needs an LLM call even on a hit).
    miss:     store on a miss only.
    feedback: store on a miss, or when the served answer turned out wrong.
    inherit:  store every request; after a hit it is stored with the answer that was served, right or wrong.
    best is the nearest stored request, source the request whose answer that entry holds."""
    b, src, s, h, m = _sim(S, np.asarray(order, np.int64), np.asarray(lab, np.int64), float(tau), POLICY[policy])
    ok = np.zeros(len(b), bool); g = b >= 0; ok[g] = lab[src[g]] == lab[np.asarray(order)[g]]
    return {"best": b, "source": src, "score": s, "hit": h, "correct": ok, "entries": m}
