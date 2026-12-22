"""Phase 1: tune and evaluate the classical baselines (B1 OUT, B2 POUT fixed alpha).
Tuning uses training seeds 0-9; evaluation uses held-out seeds 100-129 (30 seeds)."""
import itertools, json, os, sys
import numpy as np, pandas as pd
from env import BeerGame
from policies import POUT, run_policy
from metrics import episode_metrics, cvar
from scenarios import SCENARIOS

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "phase1_baselines")
os.makedirs(OUT_DIR, exist_ok=True)
TRAIN, TEST = range(0, 10), range(100, 130)
ALPHAS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
SS = [0, 2, 4, 6, 8, 10, 12, 16, 20, 24, 30]

def evaluate(scen, alpha, ss, seeds, T):
    rows = []
    for s in seeds:
        d = SCENARIOS[scen](T=T, seed=s)
        log = run_policy(BeerGame(d), POUT(alpha=alpha, safety_stock=ss))
        m = episode_metrics(log, d); m["seed"] = s; rows.append(m)
    return rows

def summarize(rows):
    c = [r["total_cost"] for r in rows]
    bw = np.array([r["bwr_cum"] for r in rows])
    return {"cost_mean": np.mean(c), "cost_sd": np.std(c), "cost_cvar95": cvar(c),
            "bwr_cum_factory": float(np.mean(bw[:, -1])), "bwr_cum_retailer": float(np.mean(bw[:, 0])),
            "fill_rate": float(np.mean([r["fill_rate_retailer"] for r in rows]))}

results = []
for scen in SCENARIOS:
    T = 25 if scen == "S1_classic" else 52
    train = [0] if scen == "S1_classic" else TRAIN
    test = [0] if scen == "S1_classic" else TEST
    best = {}
    for name, alphas in [("B1_OUT", [1.0]), ("B2_POUT", ALPHAS)]:
        grid = [(a, s, np.mean([r["total_cost"] for r in evaluate(scen, a, s, train, T)]))
                for a, s in itertools.product(alphas, SS)]
        a, s, _ = min(grid, key=lambda g: g[2])
        summ = summarize(evaluate(scen, a, s, test, T))
        results.append({"scenario": scen, "method": name, "alpha": a, "safety_stock": s, **summ})
    # trade-off illustration: strong smoothing (alpha=0.3) at the POUT-best safety stock
    s_b2 = results[-1]["safety_stock"]
    results.append({"scenario": scen, "method": "POUT_alpha0.3", "alpha": 0.3, "safety_stock": s_b2,
                    **summarize(evaluate(scen, 0.3, s_b2, test, T))})

df = pd.DataFrame(results)
df.to_csv(os.path.join(OUT_DIR, "baselines_summary.csv"), index=False)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
