"""Metrics: total cost, bullwhip ratios, NSAmp, fill rate, agent bullwhip across runs."""
import numpy as np

def episode_metrics(log, demand, burn_in=0):
    o = log["order"][burn_in:]; d = np.asarray(demand)[burn_in:]
    inv = log["inv"][burn_in:]; bl = log["backlog"][burn_in:]
    vd = d.var() if d.var() > 0 else 1e-9
    var_o = o.var(axis=0)
    bwr_cum = var_o / vd                                   # Var(O_k)/Var(D)  (cumulative)
    up = np.concatenate([[vd], var_o[:-1]])
    bwr_stage = var_o / np.maximum(up, 1e-9)               # Var(O_k)/Var(O_{k-1})
    ns = inv - bl
    return {
        "total_cost": float(log["cost"][burn_in:].sum()),
        "cost_by_echelon": log["cost"][burn_in:].sum(axis=0),
        "bwr_cum": bwr_cum, "bwr_stage": bwr_stage,
        "nsamp": ns.var(axis=0) / vd,
        "fill_rate_retailer": float(log["filled_customer"][burn_in:].sum() / max(d.sum(), 1e-9)),
    }

def agent_bullwhip(order_runs):
    """order_runs: array (R, T, n) of orders from R runs on the SAME demand path.
    Returns sigma^2_{k,t} = Var_r(q_{k,t}) (Long et al. 2026) and its time-average per echelon."""
    v = np.asarray(order_runs).var(axis=0)                # (T, n)
    return v, v.mean(axis=0)

def cvar(x, q=0.95):
    x = np.sort(np.asarray(x)); k = int(np.ceil(q * len(x)))
    return float(x[k - 1:].mean())
