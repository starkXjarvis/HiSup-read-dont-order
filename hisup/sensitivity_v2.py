"""Revision of the sensitivity analysis (Dec 2026). Changes vs sensitivity.py:
  * executors are tuned on 60 training paths (seeds 0-59) instead of 10;
  * besides the comparison with each policy tuned for its own information set, the value of reading is also
    measured at IDENTICAL executor parameters (the text-tuned parameters), which removes the tuning confound;
  * fill rates are reported for every cell.
Readers here are the oracle and SIMULATED 4B-like reading errors (no LLM calls)."""
import json, os, numpy as np
import exec_compare as X
from sensitivity import SETTINGS, READ, run
TRAIN = list(range(0, 60))
def tune(execu, level, kw, noise):
    best = None
    for a, s, th in X.GRID[execu]:
        r = [run(sd, execu, a, s, th, level, kw, noise) for sd in TRAIN]
        c, f = np.mean([x[0] for x in r]), np.mean([x[1] for x in r])
        cand = (f < X.FILL, c, a, s, th)
        if best is None or cand < best: best = cand
    return best[2:]
rows = []
for name, (kw, noise) in SETTINGS.items():
    for ex in ["inst", "ech"]:
        pn, pp = tune(ex, None, kw, noise), tune(ex, "perfect", kw, noise)
        R = {(rn, which): np.array([run(sd, ex, *(pn if which == "own" and rn == "none" else pp), lv, kw, noise) for sd in X.TEST])
             for rn, lv in READ.items() for which in ["own", "fixed"]}
        for rn in READ:
            for which in ["own", "fixed"]:
                c = R[(rn, which)][:, 0]; b = R[("none", "own" if which == "own" else "fixed")][:, 0]
                rows.append({"setting": name, "executor": ex, "reader": rn, "view": which, "params_none": pn, "params_text": pp,
                             "cost": float(c.mean()), "fill": float(R[(rn, which)][:, 1].mean()),
                             "vs_none_pct": float(100 * (c.mean() / b.mean() - 1)), "wins": int((c < b).sum()),
                             "p": float(X.wilcoxon(c, b)) if rn != "none" else None})
    print(name, [ (r["executor"], r["reader"], r["view"], round(r["vs_none_pct"], 1), round(r["fill"], 3)) for r in rows[-12:] if r["reader"] != "none"], flush=True)
X.H.BASE_SD = 1.5
json.dump(rows, open(os.path.join(X.OUT, "..", "revision", "sensitivity_v2.json"), "w"), indent=1, default=float)
