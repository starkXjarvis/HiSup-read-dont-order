"""Replay the LLM's saved weekly event plans (trace[].plan_after) through any Tier-3 executor, no LLM calls.
  python replay_plans.py <results.jsonl> [scen]   -> table per method x executor, vs shared POS with the same executor.
The plan at week t = plan_after of the last message handled at or before week t (supervisor runs before ordering)."""
import json, os, sys, collections
import numpy as np
from scenario_text import expected_level, BASE_MU
import exec_compare as X

def open_results(path):
    """Open a results .jsonl or .jsonl.gz file as text."""
    import gzip
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)

def plan_fn(trace):
    tr = sorted(trace, key=lambda e: e["week"])
    def f(t):
        cur = {}
        for e in tr:
            if e["week"] <= t: cur = e["plan_after"]
            else: break
        return expected_level(list(cur.values()), X.T) / BASE_MU
    return f

def run_trace(scen, sd, execu, p, trace):
    from env import BeerGame
    from policies import POUT, run_policy
    from executors import EchelonPOUT, run_echelon
    from metrics import episode_metrics
    d, feed, ev = X.gen(scen, sd); env = BeerGame(d); pf = plan_fn(trace)
    sup = lambda obs, env, pol: pol.set_plan(pf(obs["t"]))
    log = run_policy(env, POUT(alpha=p["alpha"], safety_stock=p["ss"]), sup) if execu == "inst" else \
          run_echelon(env, EchelonPOUT(alpha=p["alpha"], safety_stock=p["ss"], theta=p["theta"]), sup)
    m = episode_metrics(log, d); return m["total_cost"], m["fill_rate_retailer"]

if __name__ == "__main__":
    path, scen = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "hard")
    params = json.load(open(os.path.join(X.OUT, f"exec_compare_{scen}.json")))["params"]
    rows = [json.loads(l) for l in open_results(path)]
    by = collections.defaultdict(dict)
    for r in rows:
        if "trace" in r and r["trace"] and "plan_after" in r["trace"][0]: by[r["method"]][r["seed"]] = r["trace"]
    out = []
    for ex in ["inst", "ech"]:
        pp, po = params[ex]["none"], params[ex]["perfect"]
        for meth, tr in sorted(by.items()):
            seeds = sorted(tr)
            c = np.array([run_trace(scen, s, ex, po, tr[s])[0] for s in seeds])
            b = np.array([X.run(scen, s, ex, pp["alpha"], pp["ss"], None, pp["theta"])[0] for s in seeds])
            o = np.array([X.run(scen, s, ex, po["alpha"], po["ss"], "perfect", po["theta"])[0] for s in seeds])
            out.append({"executor": ex, "method": meth, "n": len(seeds), "seeds": f"{seeds[0]}-{seeds[-1]}", "cost": round(c.mean(), 1),
                        "cvar2": round(np.sort(c)[-2:].mean(), 1), "pos": round(b.mean(), 1), "oracle": round(o.mean(), 1),
                        "vs_pos": round(100 * (c.mean() / b.mean() - 1), 1), "oracle_vs_pos": round(100 * (o.mean() / b.mean() - 1), 1),
                        "share_of_oracle_gain": round((b.mean() - c.mean()) / (b.mean() - o.mean()), 2) if b.mean() > o.mean() else None,
                        "wins": int((c < b).sum()), "p": round(X.wilcoxon(c, b), 4)})
    for r in out: print(r)
    json.dump(out, open(path.replace(".jsonl", "_replay.json"), "w"), indent=1)
