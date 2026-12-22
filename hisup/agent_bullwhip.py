"""Per-echelon agent bullwhip (Long et al. 2026): AB_{k,t} = Var_r(q^{(r)}_{k,t}) across repeated runs r on the SAME
demand path, averaged over weeks t and paths. Reported in cases^2 and relative to Var(D) of the path.
  python agent_bullwhip.py <results files...>
HiSup runs are replayed through both executors (text-tuned parameters, 60-path tuning); flat-agent runs use the orders
recorded in the run (the LLM placed them)."""
import json, os, sys, collections
import numpy as np
import exec_compare as X, replay_plans as RP
from revision_cpu import sim
from revision_tables import load, P, OUT

GROUPS = {"Vote3 qwen3:4b": ["hisup_vote3_qwen3-4b_t0.7"] + [f"hisup_vote3_qwen3-4b_t0.7_r{i}" for i in range(1, 5)],
          "Flat qwen3:8b (pv3)": ["flat_llm_qwen3-8b_t0.2_pv3"] + [f"flat_llm_qwen3-8b_t0.2_r{i}_pv3" for i in range(1, 3)]}

if __name__ == "__main__":
    runs = load(sys.argv[1:]); out = []
    for path in sys.argv[1:]:                                   # LLM-ordering records carry orders, not traces
        for l in RP.open_results(path):
            r = json.loads(l)
            if r.get("orders") is not None and not r.get("trace"): runs[("hard", r["method"])][r["seed"]] = r
    for gname, methods in GROUPS.items():
        have = [m for m in methods if ("hard", m) in runs]
        if len(have) < 2: continue
        seeds = sorted(set.intersection(*[set(runs[("hard", m)]) for m in have]))
        for ex in (["inst", "ech"] if gname.startswith("Vote3") else ["llm"]):
            ab, abr, costs = [], [], []
            for s in seeds:
                d = X.gen("hard", s)[0]
                if ex == "llm": Q = np.array([runs[("hard", m)][s]["orders"] for m in have]); C = [runs[("hard", m)][s]["total_cost"] for m in have]
                else:
                    R = [sim("hard", s, ex, P[ex]["perfect"], runs[("hard", m)][s]["trace"], full=True) for m in have]
                    Q = np.array([r["orders"] for r in R]); C = [r["cost"] for r in R]
                v = Q.var(axis=0, ddof=1).mean(axis=0)          # per echelon, mean over weeks
                ab.append(v); abr.append(v / d.var()); costs.append(np.std(C, ddof=1) / np.mean(C))
            ab, abr = np.array(ab), np.array(abr)
            out.append({"group": gname, "executor": ex, "runs": len(have), "paths": len(seeds),
                        "ab_cases2": ab.mean(0).tolist(), "ab_over_varD": abr.mean(0).tolist(),
                        "share_paths_zero_ab": float(np.mean(ab.sum(1) < 1e-9)), "cost_cv_pct_mean": 100 * float(np.mean(costs)),
                        "cost_cv_pct_max": 100 * float(np.max(costs))})
            print(out[-1], flush=True)
    json.dump(out, open(os.path.join(OUT, "agent_bullwhip.json"), "w"), indent=1, default=float)
