import numpy as np, pytest
from scr.cache import simulate, SemanticCache
from scr.metrics import rates, ucb, coverage_at, pick_tau
from scr.guard import flags, conflict
from scr.data import testsuite as suite

def test_rates_identity():
    r = rates([1, 1, 0, 1], [1, 0, 0, 1]); assert (r["hits"], r["wrong"]) == (3, 1); assert r["e"] == pytest.approx(r["h"] * r["w"])
def test_simulator_matches_slow_reference():
    g = np.random.default_rng(0); V = g.normal(size=(150, 5)); V /= np.linalg.norm(V, axis=1, keepdims=True); S = (V @ V.T).astype("f4"); y = g.integers(0, 6, 150)
    for pol in ("always", "miss", "feedback", "inherit"):
        o = g.permutation(150); r = simulate(S, o, y, .8, pol); ent, label = [], []
        for i, q in enumerate(o):
            hit = False
            if ent:
                k = int(np.argmax(S[q, ent])); hit = S[q, ent[k]] >= .8
                assert r["best"][i] == ent[k] and r["hit"][i] == hit and r["correct"][i] == (label[k] == y[q])
            else: assert not r["hit"][i]
            served = label[k] if hit else y[q]
            if pol in ("always", "inherit") or not hit or (pol == "feedback" and served != y[q]): ent.append(q); label.append(served if pol == "inherit" else y[q])
        assert len(ent) == r["entries"]
def test_ucb(): assert ucb(0, 59) == pytest.approx(.0495, abs=.001); assert ucb(3, 3) == 1
def test_coverage(): assert coverage_at([.9, .8, .7, .6], np.array([True, True, False, True]), .25) == 1.0; assert coverage_at([.9, .8], np.array([False, True]), .1) == 0
def test_pick_tau():
    s = {.9: rates([1] * 100 + [0] * 100, [1] * 200), .8: rates([1] * 200, [1] * 150 + [0] * 50)}; assert pick_tau([.8, .9], s, .05) == .9
def test_guard():
    assert flags("turn on the light", "turn off the light")["opposite"]; assert flags("fee for 3 days", "fee for 5 days")["number"]
    assert flags("can I travel with visa", "can't I travel with visa")["negation"]; assert flags("train from delhi to pune", "train from pune to delhi")["order"]
    assert not conflict("how do I reset my password", "steps to reset a password")
def test_cache_class():
    V = {"a": [1, 0], "b": [.99, .141], "c": [0, 1]}; c = SemanticCache(lambda q: np.array([V[x] for x in q]), .9)
    assert c.get("a", str.upper) == ("A", False); assert c.get("b", str.upper) == ("A", True); assert c.get("c", str.upper) == ("C", False)
def test_cache_class_inherit():
    V = {"a": [1, 0], "b": [.95, .312]}; f = lambda q: np.array([V[x] for x in q]); calls = []
    ask = lambda q: calls.append(q) or q.upper()
    c = SemanticCache(f, .9, insert="inherit"); c.get("a", ask); c.get("b", ask); assert c.a == ["A", "A"] and calls == ["a"]
def test_suite():
    d = suite(); assert len(d) == 240 and d.id.is_unique and (d.category.value_counts() == 20).all() and (d.cached_query != d.new_query).all()
