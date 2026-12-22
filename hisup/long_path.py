"""Task 2.18: OR baselines on Long et al.'s exact evaluation path D = (4,4,4,4,8,...,8), 25 weeks, same costs/leads.
Fair protocol: parameters are tuned on OTHER demand (Long et al.'s training curriculum: Poisson(lambda), lambda~U(5,20),
25 weeks, 50 paths), never on the MIT path. 'Tuned on path' rows are shown only as an optimistic bound.
Deterministic path -> one run; OR policies have zero run-to-run variance."""
import itertools, json, os
import numpy as np
from env import BeerGame
from policies import POUT, run_policy
from executors import EchelonPOUT, run_echelon
from metrics import episode_metrics

MIT = np.array([4] * 4 + [8] * 21, float)
rng = np.random.default_rng(2026)
TRAIN = [rng.poisson(rng.uniform(5, 20), 25).astype(float) for _ in range(50)]

class Local:    # no information sharing: each echelon forecasts its own incoming orders
    def __call__(self, obs, env, pol): pol.set_plan(None)
class Shared:   # shared POS (orchestrator shares customer demand)
    def __call__(self, obs, env, pol): pol.set_plan(np.ones(40))

def cost(d, kind, a, s, th=0.3, init=4.0):
    env = BeerGame(d)
    if kind == "ech": log = run_echelon(env, EchelonPOUT(alpha=a, safety_stock=s, theta=th, init_forecast=init), Shared())
    else: log = run_policy(env, POUT(alpha=a, safety_stock=s, theta=th, init_forecast=init), Local() if kind == "local" else Shared())
    m = episode_metrics(log, d); return m["total_cost"], m["fill_rate_retailer"], m["bwr_cum"][-1]

GRID = list(itertools.product([0.05, 0.1, 0.2, 0.3, 0.5, 1.0], [0, 4, 8, 12, 16, 20, 24, 30], [0.1, 0.3, 0.5]))
def tune(kind, paths):
    return min(GRID, key=lambda g: np.mean([cost(d, kind, *g, init=float(np.mean(d[:4])))[0] for d in paths]))

rows = []
for kind, name in [("local", "POUT, no sharing (local orders)"), ("shared", "POUT, shared POS"), ("ech", "Echelon POUT, shared POS")]:
    g = tune(kind, TRAIN); c, f, b = cost(MIT, kind, *g)
    gp = tune(kind, [MIT]); cp, fp, bp = cost(MIT, kind, *gp)
    rows.append({"policy": name, "params_curriculum": g, "cost": round(c, 1), "fill": round(f, 3), "bwr_factory": round(b, 2),
                 "params_on_path": gp, "cost_tuned_on_path": round(cp, 1)})
# classic OUT (alpha=1), no sharing, ss tuned on curriculum
g = min([(1.0, s, th) for s in [0, 4, 8, 12, 16, 20, 24, 30] for th in [0.1, 0.3, 0.5]], key=lambda g: np.mean([cost(d, "local", *g, init=float(np.mean(d[:4])))[0] for d in TRAIN]))
c, f, b = cost(MIT, "local", *g); rows.insert(0, {"policy": "OUT (alpha=1), no sharing", "params_curriculum": g, "cost": round(c, 1), "fill": round(f, 3), "bwr_factory": round(b, 2)})
for r in rows: print(r)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "long_path"); os.makedirs(out, exist_ok=True)
json.dump(rows, open(os.path.join(out, "long_mit_path.json"), "w"), indent=1, default=float)
