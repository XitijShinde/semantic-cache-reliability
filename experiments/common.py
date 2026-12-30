import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from scr.data import *; from scr.embed import embed, cross_score, NAMES
RES = ROOT / "results"; N, CAL, SEEDS = 12000, 4000, range(5)
GRID = {"minilm": [.50, .55, .60, .65, .70, .75, .80, .85, .90, .925, .95, .97, .98, .99], "potion": [.50, .55, .60, .65, .70, .75, .80, .85, .90, .925, .95, .97, .98, .99],
        "bge": [.70, .75, .80, .825, .85, .875, .90, .92, .94, .95, .96, .97, .98, .99], "me5": [.86, .88, .89, .90, .91, .92, .93, .94, .95, .96, .97, .98, .985, .99]}
def stream(ds, model, seed):
    """A shuffled stream of N distinct requests. The first CAL are used for calibration, the rest for testing."""
    t, y = STREAMS[ds](); E = embed(model, t); i = np.random.default_rng(seed).permutation(len(t))[:N]
    return t[i], y[i], (E[i] @ E[i].T).astype(np.float32), i
