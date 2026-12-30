"""Datasets. Each loader returns (texts, label ids). Two requests share an answer exactly when their labels are equal."""
import json, pathlib, re
import numpy as np, pandas as pd
D = pathlib.Path(__file__).resolve().parents[1] / "data"
norm = lambda s: re.sub(r"\s+", " ", str(s)).strip()

def _finish(t, y):
    d = pd.DataFrame({"t": [norm(x) for x in t], "y": y}); d["k"] = d.t.str.lower()
    d = d[d.t.str.len() > 0].drop_duplicates("k")
    return d.t.to_numpy(object), pd.factorize(d.y)[0]

def banking():
    """BANKING77: 77 fine-grained intents of one bank's customers. One intent, one answer."""
    d = pd.concat([pd.read_csv(D / f"banking_{s}.csv") for s in ("train", "test")]); return _finish(d.text, d.category)

def clinc():
    """CLINC150: 150 intents in 10 domains. Every out-of-scope request gets a label of its own, so any hit on it is wrong."""
    j = json.loads((D / "clinc_full.json").read_text()); r = [x for s in ("train", "val", "test") for x in j[s]]
    o = [x[0] for s in ("oos_train", "oos_val", "oos_test") for x in j[s]]
    return _finish([x[0] for x in r] + o, [x[1] for x in r] + [f"oos_{i}" for i in range(len(o))])

def _slots(a): return "|".join(sorted(norm(x.lower()).replace(" :", ":") for x in re.findall(r"\[([^\]]+)\]", str(a))))

def hwu(strict=True):
    """HWU64 home assistant. strict: same intent AND same annotated slot values. Open-ended 'general' and 'qa' scenarios are
    dropped, because their requests are not fully described by intent and slots."""
    d = pd.read_csv(D / "hwu.csv", sep=";"); d = d[d.answer_normalised.notna() & ~d.scenario.isin(["general", "qa"]) & (d.status != "IRR")]
    y = d.scenario + "_" + d.intent + ("#" + d.answer_annotation.map(_slots) if strict else "")
    return _finish(d.answer_annotation.map(lambda a: re.sub(r"\[[^\]:]+:\s*([^\]]+)\]", r"\1", str(a))), y)

def hinglish():
    d = pd.concat([pd.read_csv(D / f"hinglish_{s}.tsv", sep="\t", quoting=3) for s in ("train", "validation", "test")])
    d = d.dropna(subset=["en_query", "cs_query", "en_parse"]); return d.reset_index(drop=True)

STREAMS = {"banking": banking, "clinc": clinc, "hwu": hwu}
TITLES = {"banking": "BANKING77", "clinc": "CLINC150", "hwu": "HWU64 (intent + slots)"}
def testsuite(): return pd.read_csv(D.parent / "testsuite" / "cases.csv")
