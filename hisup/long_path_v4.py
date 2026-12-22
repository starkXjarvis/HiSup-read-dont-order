"""Long et al. (2026, v4) external reference point, re-run with the training curriculum described in v4:
demand ~ normal(mu, sigma) truncated to [0, 50], mu ~ U(8, 20), sigma ~ U(2, 6), 25 weeks, 50 paths (rounded to integers).
OR policies are tuned on these paths only and evaluated once on the MIT path (4,4,4,4,8,...,8)."""
import json, os, numpy as np
import long_path as LP
rng = np.random.default_rng(2026)
def path():
    mu, sd = rng.uniform(8, 20), rng.uniform(2, 6)
    return np.clip(np.round(rng.normal(mu, sd, 25)), 0, 50).astype(float)
TRAIN = [path() for _ in range(50)]
rows = []
for kind, name in [("local", "POUT, no sharing (local orders)"), ("shared", "POUT, shared POS"), ("ech", "Echelon POUT, shared POS")]:
    g = LP.tune(kind, TRAIN); c, f, b = LP.cost(LP.MIT, kind, *g)
    rows.append({"policy": name, "params": g, "cost": round(c, 1), "fill": round(f, 3), "bwr_factory": round(b, 2)})
g = min([(1.0, s, th) for s in [0, 4, 8, 12, 16, 20, 24, 30] for th in [0.1, 0.3, 0.5]],
        key=lambda g: np.mean([LP.cost(d, "local", *g, init=float(np.mean(d[:4])))[0] for d in TRAIN]))
c, f, b = LP.cost(LP.MIT, "local", *g); rows.insert(0, {"policy": "OUT (alpha=1), no sharing", "params": g, "cost": round(c, 1), "fill": round(f, 3), "bwr_factory": round(b, 2)})
for r in rows: print(r)
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "long_path", "long_mit_path_v4curriculum.json"), "w"), indent=1, default=float)
