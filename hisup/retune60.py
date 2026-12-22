"""Re-tune both executors on 60 training paths (seeds 0-59) instead of 10, with and without text (oracle).
Same grid and the same rule as exec_compare.tune: minimise mean cost subject to mean retailer fill >= 0.95."""
import json, os, sys, numpy as np
import exec_compare as X
from revision_cpu import sim
SCEN = sys.argv[1] if len(sys.argv) > 1 else "hard"
TRAIN = list(range(0, 60))
out = {}
for ex in ["inst", "ech"]:
    out[ex] = {}
    for key, plan in [("none", "none"), ("perfect", "oracle")]:
        best = None
        for a, s, th in X.GRID[ex]:
            r = [sim(SCEN, sd, ex, {"alpha": a, "ss": s, "theta": th}, plan) for sd in TRAIN]
            c, f = np.mean([x["cost"] for x in r]), np.mean([x["fill"] for x in r])
            cand = (f < 0.95, c, a, s, th, f)
            if best is None or cand < best: best = cand
        out[ex][key] = {"alpha": best[2], "ss": best[3], "theta": best[4], "train_cost": round(best[1], 1), "train_fill": round(best[5], 4)}
        print(ex, key, out[ex][key], flush=True)
os.makedirs(os.path.join(X.OUT, "..", "revision"), exist_ok=True)
json.dump(out, open(os.path.join(X.OUT, "..", "revision", f"params_train60_{SCEN}.json"), "w"), indent=1)
