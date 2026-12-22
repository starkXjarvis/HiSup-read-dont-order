"""Pilot: is there headroom for a supervisor that changes alpha over time?
Rule-based adaptive supervisor (B5 prototype): every K weeks, look at the trend of retailer demand
and current backlog; use strong correction (alpha_hi) when demand is rising or backlog exists,
heavy smoothing (alpha_lo) otherwise. Grid-tuned on train seeds, s.t. fill rate >= 95%."""
import itertools, numpy as np, pandas as pd, os
from env import BeerGame
from policies import POUT, run_policy
from metrics import episode_metrics, cvar
from scenarios import SCENARIOS
TRAIN, TEST = range(0, 10), range(100, 130)

def make_sup(a_lo, a_hi, K=2, win=4):
    def sup(obs, env, pol):
        t = obs["t"]
        if t % K or t < win: return
        d = env.D[max(0, t - win):t]
        rising = d[-win // 2:].mean() > d[:win // 2].mean() * 1.05
        stressed = obs["backlog"].sum() > 0
        pol.set_params(alpha=a_hi if (rising or stressed) else a_lo)
    return sup

def ev(scen, a_lo, a_hi, ss, seeds, T=52):
    out = []
    for sd in seeds:
        d = SCENARIOS[scen](T=T, seed=sd)
        out.append(episode_metrics(run_policy(BeerGame(d), POUT(alpha=a_lo, safety_stock=ss), make_sup(a_lo, a_hi)), d))
    return out

rows = []
for scen in ["S2_stationary", "S3_seasonal", "S4_shock", "S5_jump"]:
    grid = []
    for a_lo, a_hi, ss in itertools.product([0.02, 0.05, 0.1], [0.2, 0.3, 0.5, 0.7], [8, 12, 16, 20, 24, 30]):
        r = ev(scen, a_lo, a_hi, ss, TRAIN)
        grid.append((a_lo, a_hi, ss, np.mean([x["total_cost"] for x in r]), np.mean([x["fill_rate_retailer"] for x in r])))
    feas = [g for g in grid if g[4] >= 0.95] or [max(grid, key=lambda g: g[4])]
    a_lo, a_hi, ss, _, _ = min(feas, key=lambda g: g[3])
    r = ev(scen, a_lo, a_hi, ss, TEST); c = [x["total_cost"] for x in r]
    rows.append({"scenario": scen, "a_lo": a_lo, "a_hi": a_hi, "ss": ss, "cost_mean": np.mean(c), "cost_cvar95": cvar(c),
                 "bwr_cum_factory": np.mean([x["bwr_cum"][-1] for x in r]), "fill_rate": np.mean([x["fill_rate_retailer"] for x in r])})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "phase1_baselines", "pilot_rule_adaptive_fill95.csv"), index=False)
print(df.round(3).to_string(index=False))
