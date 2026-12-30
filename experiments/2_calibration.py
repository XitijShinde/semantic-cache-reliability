"""Does a threshold chosen on the first 4,000 requests keep its promise on the next 8,000?"""
from common import *; from scr.metrics import pick_tau
d = pd.read_csv(RES / "stream.csv"); d = d[d.labels == "strict"]; rows = []
RULES = {"request error, bound": ("e", True), "wrong-hit share, point": ("w", False), "wrong-hit share, bound": ("w", True)}
for (ds, m, sd), g in d.groupby(["ds", "model", "seed"]):
    for deploy in ("miss", "always"):
        te = g[(g.part == "test") & (g.policy == deploy)].set_index("tau")
        for calib in ("miss", "always"):
            ca = {r["tau"]: r for r in g[(g.part == "cal") & (g.policy == calib)].to_dict("records")}
            for target in (.02, .05, .10):
                for name, (meas, b) in RULES.items():
                    tau = pick_tau(GRID[m], ca, target, meas, b); r = te.loc[tau] if tau is not None else dict(h=0, e=0, w=0)
                    rows.append(dict(ds=ds, model=m, seed=sd, deployed=deploy, calibrated_on=calib, target=target, rule=name, tau=tau, h=r["h"], e=r["e"], w=0 if np.isnan(r["w"]) else r["w"]))
r = pd.DataFrame(rows); r.to_csv(RES / "calibration.csv", index=False)
# threshold carried from one dataset to another (hit bound, same insertion rule, 5% target)
q = r[(r.rule == "wrong-hit share, bound") & (r.deployed == r.calibrated_on) & (r.target == .05)]; out = []
for _, x in q.iterrows():
    for ds2 in STREAMS:
        if x.tau is None or np.isnan(x.tau): continue
        y = d[(d.ds == ds2) & (d.model == x.model) & (d.seed == x.seed) & (d.policy == x.deployed) & (d.part == "test") & (d.tau == x.tau)].iloc[0]
        out.append(dict(source=x.ds, target_ds=ds2, model=x.model, seed=x.seed, policy=x.deployed, tau=x.tau, h=y.h, w=y.w))
pd.DataFrame(out).to_csv(RES / "transfer.csv", index=False)
