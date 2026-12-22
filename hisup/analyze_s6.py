"""Analyse S6 results: summary table, paired Wilcoxon tests vs pos_shared, and LLM extraction accuracy."""
import json, os, sys, itertools
import numpy as np, pandas as pd
from scenario_text import generate
from metrics import cvar
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "s6_text_signals")
rows = [json.loads(l) for l in open(os.path.join(OUT, "results.jsonl"))]
df = pd.DataFrame([{"method": r["method"], "seed": r["seed"], "cost": r["total_cost"], "fill": r["fill"],
                    "bwr_factory": r["bwr_cum"][-1], "llm_calls": r.get("llm_calls", 0),
                    "tokens": r.get("tokens", 0), "seconds": r.get("seconds", 0)} for r in rows])
summ = df.groupby("method").agg(n=("seed", "count"), cost=("cost", "mean"), cost_sd=("cost", "std"),
        cost_cvar95=("cost", cvar), fill=("fill", "mean"), bwr_factory=("bwr_factory", "mean"),
        llm_calls=("llm_calls", "mean"), tokens=("tokens", "mean"), sec_per_run=("seconds", "mean"))
print("=== Summary (test seeds) ==="); print(summ.round(3).to_string())

def wilcoxon(x, y):
    d = np.asarray(x) - np.asarray(y); d = d[d != 0]; n = len(d)
    if n == 0: return 1.0
    r = pd.Series(np.abs(d)).rank().values; W = min(r[d > 0].sum(), r[d < 0].sum())
    mu, sd = n * (n + 1) / 4, np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (W - mu) / sd
    from math import erf, sqrt
    return 2 * (0.5 * (1 + erf(z / sqrt(2))))        # two-sided, normal approximation
piv = df.pivot(index="seed", columns="method", values="cost").dropna()
print("\n=== Paired comparison vs pos_shared (cost; negative = better) ===")
for m in piv.columns:
    if m == "pos_shared": continue
    diff = (piv[m] - piv["pos_shared"]) / piv["pos_shared"] * 100
    print(f"{m:32s} mean diff {diff.mean():7.1f}%  median {diff.median():7.1f}%  wins {int((piv[m] < piv['pos_shared']).sum())}/{len(piv)}  p={wilcoxon(piv[m], piv['pos_shared']):.4f}")

print("\n=== LLM extraction accuracy (HiSup-Extract) ===")
for name in sorted({r["method"] for r in rows if "extract" in r["method"]}):
    tp = fp = fn = tn = 0; start_err, dur_err, pct_err = [], [], []
    for r in [r for r in rows if r["method"] == name]:
        _, feed, events = generate(r["seed"], 52)
        for tr in r["trace"]:
            ans = tr["answer"] if isinstance(tr["answer"], dict) else {}
            said = ans.get("relevant") is True
            if tr["real"] and said: tp += 1
            elif tr["real"] and not said: fn += 1
            elif not tr["real"] and said: fp += 1
            else: tn += 1
            if tr["real"] and said:
                ev = min(events, key=lambda e: abs(e["released"] - tr["week"]))
                start_err.append(abs(ans["start_week"] - ev["start"])); dur_err.append(abs(ans["duration_weeks"] - ev["duration"]))
                pct_err.append(abs(ans["demand_change_pct"] - ev["pct"]))
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    print(f"{name}: relevance precision {prec:.3f} recall {rec:.3f} (TP {tp} FP {fp} FN {fn} TN {tn}); "
          f"exact start {np.mean(np.array(start_err) == 0):.3f}, exact duration {np.mean(np.array(dur_err) == 0):.3f}, "
          f"mean |pct error| {np.mean(pct_err):.1f} pts")
summ.to_csv(os.path.join(OUT, "summary.csv"))
