"""Table 4: LLM-as-orderer baselines on S6-hard (flat agents, OR->LLM) vs HiSup, same seeds.
  python final_baselines.py <final_results_B.jsonl>"""
import json, sys, os
import numpy as np
import exec_compare as X, final_analysis as F
OUT = F.OUT
R = [json.loads(l) for l in F.RP.open_results(sys.argv[1])]
meth = {"flat_llm_qwen3-8b_t0.2_pv3": "Flat LLM agents, qwen3:8b (pv3)", "orllm_qwen3-8b_t0.2": "OR->LLM, qwen3:8b"}
rows = []
P = F.P
for m, name in meth.items():
    rs = {r["seed"]: r for r in R if r["method"] == m}
    if not rs: continue
    seeds = sorted(rs); c = np.array([rs[s]["total_cost"] for s in seeds])
    b = np.array([F.full_metrics(s, "inst", P["inst"]["none"])[0] for s in seeds])
    be = np.array([F.full_metrics(s, "ech", P["ech"]["none"])[0] for s in seeds])
    lo, hi = F.boot_ci(c, b)
    rows.append({"method": name, "n": len(seeds), "cost": c.mean(), "median": float(np.median(c)), "cvar": np.sort(c)[-3:].mean(),
                 "fill": np.mean([rs[s]["fill"] for s in seeds]), "bwr": np.mean([rs[s]["bwr_cum"][-1] for s in seeds]),
                 "vs_pos_inst": 100 * (c.mean() / b.mean() - 1), "ci": [lo, hi], "wins": int((c < b).sum()), "p": X.wilcoxon(c, b),
                 "vs_pos_ech": 100 * (c.mean() / be.mean() - 1),
                 "invalid_per_run": np.mean([rs[s].get("invalid", 0) for s in seeds]),
                 "overrides_per_run": np.mean([rs[s].get("overrides", 0) or 0 for s in seeds]),
                 "calls": np.mean([rs[s].get("llm_calls", 0) for s in seeds]), "sec": np.mean([rs[s].get("seconds", 0) for s in seeds]),
                 "seeds": f"{seeds[0]}-{seeds[-1]}"})
json.dump(rows, open(os.path.join(OUT, "table_baselines.json"), "w"), indent=1, default=float)
for r in rows: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
