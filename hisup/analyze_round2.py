"""Round-2 analysis: (a) agent bullwhip on S6 (repeats r0-r4 of HiSup-Extract v2),
(b) S6-hard summary + paired tests vs shared POS, (c) S6-hard message-handling accuracy per model,
(d) flat LLM agents vs HiSup on S6."""
import json, os, re, numpy as np, pandas as pd
from math import erf, sqrt
from scenario_text_hard import generate as gen_hard
from metrics import cvar
A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
def load(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def wil(x, y):
    d = np.asarray(x) - np.asarray(y); d = d[d != 0]; n = len(d)
    if n < 5: return float("nan")
    r = np.argsort(np.argsort(np.abs(d))) + 1.0; W = min(r[d > 0].sum(), r[d < 0].sum())
    return 2 * 0.5 * (1 + erf(((W - n*(n+1)/4) / sqrt(n*(n+1)*(2*n+1)/24)) / sqrt(2)))
def table(rows, base="pos_shared"):
    df = pd.DataFrame([{"method": r["method"], "seed": r["seed"], "cost": r["total_cost"], "fill": r["fill"],
                        "bwr": r["bwr_cum"][-1], "calls": r.get("llm_calls", 0), "sec": r.get("seconds", 0)} for r in rows])
    s = df.groupby("method").agg(n=("seed", "count"), cost=("cost", "mean"), cvar95=("cost", cvar), fill=("fill", "mean"),
                                 bwr_factory=("bwr", "mean"), llm_calls=("calls", "mean"), sec_per_run=("sec", "mean"))
    piv = df.pivot(index="seed", columns="method", values="cost")
    if base in piv:
        ex = {}
        for m in piv.columns:
            if m == base: continue
            ok = piv[[m, base]].dropna()
            ex[m] = {"vs_base_%": ((ok[m] - ok[base]) / ok[base] * 100).mean(), "wins": f"{int((ok[m] < ok[base]).sum())}/{len(ok)}", "p": wil(ok[m], ok[base])}
        s = s.join(pd.DataFrame(ex).T)
    return s
print("=== (a) Agent bullwhip on S6: Var across repeats of orders (same demand path, different LLM seeds) ===")
s6 = load(f"{A}/s6_text_signals/results.jsonl")
reps = [r for r in s6 if r["method"].startswith("hisup_extract_qwen3-4b_v2_t0.2")]
by = {}
for r in reps: by.setdefault(r["seed"], []).append(np.array(r["orders"]))
v = [np.stack(o).var(axis=0) for o in by.values() if len(o) >= 2]
nrep = sorted({len(o) for o in by.values()})
if v:
    V = np.stack(v)                                   # (seeds, T, 4)
    print(f"seeds {len(v)}, repeats per seed {nrep}; mean Var_r(q) per echelon {V.mean(axis=(0,1)).round(4).tolist()}; "
          f"share of (seed,week,echelon) cells with any variation {(V > 1e-9).mean():.4f}")
    costs = {}
    for r in reps: costs.setdefault(r["seed"], []).append(r["total_cost"])
    cv = np.mean([np.std(c) / np.mean(c) for c in costs.values() if len(c) >= 2])
    print(f"mean run-to-run CV of total cost: {cv*100:.2f}%  (Long et al. 2026 flat agents: 26-52%)")
print("\n=== (b) S6-hard ===")
hard = load(f"{A}/s6_hard_messages/results.jsonl")
if hard: print(table(hard).round(3).to_string())
print("\n=== (c) S6-hard message handling accuracy ===")
for m in sorted({r["method"] for r in hard if "extract3" in r["method"]}):
    stats = {"decoy_ignored": [], "new_action": [], "new_exact": [], "update_action": [], "update_exact": [], "cancel_action": []}
    for r in [r for r in hard if r["method"] == m]:
        _, feed, events = gen_hard(r["seed"], 52)
        for tr in r["trace"]:
            a = tr["answer"] if isinstance(tr["answer"], dict) else {}
            act = a.get("action")
            if not tr["real"]: stats["decoy_ignored"].append(act == "ignore"); continue
            ev = events[tr["event"]]; vs = [x for x in ev["versions"] if x["week"] == tr["week"]]
            if not vs: continue
            v0 = vs[0]
            if v0["action"] == "new":
                stats["new_action"].append(act == "new")
                if act == "new":
                    stats["new_exact"].append(a.get("start_week") == v0["start"] and a.get("duration_weeks") == v0["duration"]
                                              and abs(a.get("demand_change_pct", 0) - v0["pct"]) <= 10)
            elif v0["action"] == "update":
                stats["update_action"].append(act == "update")
                if act == "update":
                    stats["update_exact"].append(a.get("start_week") == v0["start"] and abs(a.get("demand_change_pct", 0) - v0["pct"]) <= 10)
            else:
                stats["cancel_action"].append(act == "cancel")
    print(m, {k: (f"{np.mean(x):.2f} (n={len(x)})" if x else "-") for k, x in stats.items()})
print("\n=== (d) Flat LLM agents on S6 vs HiSup ===")
flat = load(f"{A}/s6_text_signals/results_round2.jsonl")
if flat:
    comb = [r for r in s6 if r["method"] in ("pos_shared", "oracle", "fixed_POUT", "hisup_direct_qwen3-4b")] + flat
    print(table(comb).round(3).to_string())
    print("invalid replies per run:", np.mean([r.get("invalid", 0) for r in flat]))
