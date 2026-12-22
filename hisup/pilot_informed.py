"""Pilot 2: value of FORWARD-LOOKING information (what an LLM could read from text, e.g.
'promotion in 3 weeks' or a seasonal calendar). The informed supervisor knows the expected demand
level H weeks ahead (seasonal mean / announced shock) and pre-positions stock by raising each
echelon's safety stock in proportion to the expected increase. Upper-bound test, not the LLM yet."""
import itertools, numpy as np, pandas as pd, os
from env import BeerGame
from policies import POUT, run_policy
from metrics import episode_metrics, cvar
from scenarios import SCENARIOS
TRAIN, TEST = range(0, 10), range(100, 130)

def expected_level(scen, T):
    t = np.arange(T + 10)
    if scen == "S3_seasonal": return 8 + 4 * np.sin(2 * np.pi * t / 26)
    if scen == "S4_shock":   e = np.full(T + 10, 8.0); e[20:26] *= 1.5; return e
    return np.full(T + 10, 8.0)

def make_sup(scen, T, H, gain, base_ss):
    E = expected_level(scen, T)
    def sup(obs, env, pol):
        t = obs["t"]
        delta = E[t + H] - E[t]                         # announced / known change ahead
        pol.set_params(safety_stock=np.maximum(0, base_ss + gain * delta * 4))  # 4 ~ lead+1
    return sup

def ev(scen, a, ss, H, g, seeds, T=52):
    out = []
    for sd in seeds:
        d = SCENARIOS[scen](T=T, seed=sd)
        out.append(episode_metrics(run_policy(BeerGame(d), POUT(alpha=a, safety_stock=ss), make_sup(scen, T, H, g, ss)), d))
    return out

rows = []
for scen in ["S3_seasonal", "S4_shock"]:
    grid = []
    for a, ss, H, g in itertools.product([0.05, 0.1, 0.2, 0.3], [8, 12, 16, 20, 24, 30], [2, 3, 4, 6], [0.5, 1.0, 1.5, 2.0]):
        r = ev(scen, a, ss, H, g, TRAIN)
        grid.append((a, ss, H, g, np.mean([x["total_cost"] for x in r]), np.mean([x["fill_rate_retailer"] for x in r])))
    feas = [x for x in grid if x[5] >= 0.95] or [max(grid, key=lambda x: x[5])]
    a, ss, H, g, _, _ = min(feas, key=lambda x: x[4])
    r = ev(scen, a, ss, H, g, TEST); c = [x["total_cost"] for x in r]
    rows.append({"scenario": scen, "alpha": a, "base_ss": ss, "lookahead_H": H, "gain": g, "cost_mean": np.mean(c),
                 "cost_cvar95": cvar(c), "bwr_cum_factory": np.mean([x["bwr_cum"][-1] for x in r]),
                 "fill_rate": np.mean([x["fill_rate_retailer"] for x in r])})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "phase1_baselines", "pilot_informed_fill95.csv"), index=False)
print(df.round(3).to_string(index=False))
