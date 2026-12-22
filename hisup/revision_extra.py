"""Extra revision numbers under the 60-path tuning: TOST equivalence vs oracle, pairwise reader comparisons,
largest order and binding of the order limit, block-wise results. python revision_extra.py <results files...>"""
import json, os, sys
import numpy as np
import exec_compare as X
from revision_cpu import sim
from revision_tables import load, P, OUT, LABEL

def tost(c, o, rng=None, n=10000):
    rng = np.random.default_rng(1) if rng is None else rng
    idx = rng.integers(0, len(c), (n, len(c))); r = 100 * (c[idx].mean(1) / o[idx].mean(1) - 1)
    lo, hi = np.percentile(r, [5, 95]); return {"diff_pct": 100 * (c.mean() / o.mean() - 1), "ci90": [lo, hi], "min_margin": max(abs(lo), abs(hi)), "p_wilcoxon": X.wilcoxon(c, o)}

if __name__ == "__main__":
    runs = load(sys.argv[1:]); res = {"tost": [], "pairwise": [], "max_order": [], "blocks": []}
    S = list(range(100, 160))
    cost = {}
    for (scen, m), rs in runs.items():
        for ex in ["inst", "ech"]:
            for s, r in rs.items():
                x = sim(scen, s, ex, P[ex]["perfect"], r["trace"], full=True)
                cost[(scen, m, ex, s)] = x["cost"]
                res["max_order"].append((scen, m, ex, s, float(x["orders"].max())))
    for ex in ["inst", "ech"]:
        for scen in ["hard", "para"]:
            o = {s: sim(scen, s, ex, P[ex]["perfect"], "oracle")["cost"] for s in range(100, 220)}
            for (sc, m), rs in runs.items():
                if sc != scen: continue
                seeds = sorted(rs)
                for blk in [[s for s in seeds if s < 160], [s for s in seeds if s >= 160]]:
                    if len(blk) < 20: continue
                    c = np.array([cost[(scen, m, ex, s)] for s in blk]); oo = np.array([o[s] for s in blk])
                    res["tost"].append({"scen": scen, "method": LABEL.get(m, m), "executor": ex, "seeds": f"{blk[0]}-{blk[-1]}", **tost(c, oo)})
        for a, b in [("hisup_vote3_qwen3-4b_t0.7", "hisup_extract3_qwen3-4b_t0.7"), ("hisup_vote3_qwen3-8b_t0.7", "hisup_extract3_qwen3-8b_t0.7"),
                     ("hisup_vote3_qwen3-4b_t0.7", "hisup_vote3_qwen3-8b_t0.7"), ("hisup_vote3_qwen3-4b_t0.7", "hisup_vote3_gemma3-4b_t0.7")]:
            if ("hard", a) in runs and ("hard", b) in runs:
                s = sorted(set(runs[("hard", a)]) & set(runs[("hard", b)]) & set(S))
                ca = np.array([cost[("hard", a, ex, x)] for x in s]); cb = np.array([cost[("hard", b, ex, x)] for x in s])
                res["pairwise"].append({"executor": ex, "a": LABEL.get(a, a), "b": LABEL.get(b, b), "n": len(s), "mean_a": ca.mean(), "mean_b": cb.mean(),
                                        "diff_pct": 100 * (ca.mean() / cb.mean() - 1), "p": X.wilcoxon(ca, cb)})
        # no-text references: largest orders
        for key in ["none", "perfect"]:
            mo = max(float(sim("hard", s, ex, P[ex][key], "none", full=True)["orders"].max()) for s in S)
            mo2 = max(float(sim("hard", s, ex, P[ex]["perfect"], "oracle", full=True)["orders"].max()) for s in S)
            res["max_order"].append(("hard", f"no-text@{key}", ex, -1, mo)); res["max_order"].append(("hard", "oracle", ex, -1, mo2))
    mx = {}
    for scen, m, ex, s, v in res["max_order"]: mx[(scen, m, ex)] = max(mx.get((scen, m, ex), 0), v)
    res["max_order_summary"] = {f"{k[0]}|{LABEL.get(k[1], k[1])}|{k[2]}": v for k, v in sorted(mx.items())}
    del res["max_order"]
    json.dump(res, open(os.path.join(OUT, "revision_extra.json"), "w"), indent=1, default=float)
    for k in ["tost", "pairwise"]:
        for r in res[k]: print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()})
    print(json.dumps(res["max_order_summary"], indent=0))
