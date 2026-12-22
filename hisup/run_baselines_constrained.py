"""Variant: tune POUT to minimise cost SUBJECT TO retailer fill rate >= 95% (train seeds),
and run a 104-week horizon so that inventory drift under heavy smoothing shows up."""
import itertools, os, numpy as np, pandas as pd
from env import BeerGame
from policies import POUT, run_policy
from metrics import episode_metrics, cvar
from scenarios import SCENARIOS
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "phase1_baselines")
TRAIN, TEST = range(0, 10), range(100, 130)
ALPHAS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
SS = [0, 2, 4, 6, 8, 10, 12, 16, 20, 24, 30]
def ev(scen, a, s, seeds, T):
    out = []
    for sd in seeds:
        d = SCENARIOS[scen](T=T, seed=sd); out.append(episode_metrics(run_policy(BeerGame(d), POUT(alpha=a, safety_stock=s)), d))
    return out
rows = []
for scen in [k for k in SCENARIOS if k != "S1_classic"]:
    for T in (52, 104):
        grid = []
        for a, s in itertools.product(ALPHAS, SS):
            r = ev(scen, a, s, TRAIN, T)
            grid.append((a, s, np.mean([x["total_cost"] for x in r]), np.mean([x["fill_rate_retailer"] for x in r])))
        feas = [g for g in grid if g[3] >= 0.95] or [max(grid, key=lambda g: g[3])]
        a, s, _, _ = min(feas, key=lambda g: g[2])
        r = ev(scen, a, s, TEST, T); c = [x["total_cost"] for x in r]
        rows.append({"scenario": scen, "T": T, "alpha": a, "ss": s, "cost_mean": np.mean(c), "cost_cvar95": cvar(c),
                     "bwr_cum_factory": np.mean([x["bwr_cum"][-1] for x in r]),
                     "fill_rate": np.mean([x["fill_rate_retailer"] for x in r])})
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT_DIR, "pout_constrained_fill95.csv"), index=False)
print(df.round(3).to_string(index=False))
