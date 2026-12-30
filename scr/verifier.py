"""Learned verifier: logistic regression over similarity, cross-encoder score, word overlap and the guard flags."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .guard import flags, toks
NAMES = ["similarity", "cross-encoder", "jaccard", "length ratio", "number", "negation", "time", "opposite", "order"]
def features(new, cached, sim, ce):
    X = []
    for a, b, s, c in zip(new, cached, sim, ce):
        A, B = set(toks(a)), set(toks(b)); f = flags(a, b)
        X.append([s, c, len(A & B) / max(1, len(A | B)), min(len(a), len(b)) / max(1, max(len(a), len(b)))] + [float(f[k]) for k in NAMES[4:]])
    return np.array(X, float)
def fit(X, y): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
