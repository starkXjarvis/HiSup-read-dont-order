"""Round-3 analysis on S6-hard: message-level error types of HiSup-Extract (v3, vote) vs ground truth, and how much of
each method's cost gap to the oracle comes from seeds with each error type. Also summaries for OR->LLM on S6.
  python analyze_v4.py <results.jsonl of s6_hard_messages> [<results_round2.jsonl of s6_text_signals>]"""
import json, sys, numpy as np
from collections import Counter, defaultdict
from scenario_text_hard import generate
from scenario_text import expected_level, BASE_MU

def truth_at(ev, week):
    vs = [v for v in ev["versions"] if v["week"] == week]
    return vs[-1] if vs else None

def classify(entry, events):
    a = entry.get("decision", entry.get("answer"))
    act = a.get("action") if isinstance(a, dict) else None
    if not entry["real"]:
        return "decoy_acted" if act in ("new", "update", "cancel") else "ok_decoy"
    tv = truth_at(events[entry["event"]], entry["week"])
    if act in (None, "ignore"): return "missed_" + tv["action"]
    if act != tv["action"]: return f"wrong_action({tv['action']}->{act})"
    if act == "cancel": return "ok"
    s = a.get("start", a.get("start_week")); p = a.get("pct", a.get("demand_change_pct")); d = a.get("duration", a.get("duration_weeks"))
    errs = []
    try:
        if int(s) != tv["start"]: errs.append(f"timing({int(s) - tv['start']:+d})")
        if abs(float(p) - tv["pct"]) > 10: errs.append("size")
        if int(d) != tv["duration"]: errs.append("duration")
    except (TypeError, ValueError): errs.append("bad_numbers")
    return "+".join(errs) if errs else "ok"

def main(hard_path, s6_path=None):
    R = [json.loads(l) for l in open(hard_path)]
    cost = defaultdict(dict)
    for r in R: cost[r["method"]][r["seed"]] = r["total_cost"]
    orc = cost.get("oracle", {}); pos = cost.get("pos_shared", {})
    for m in sorted(k for k in cost if k.startswith(("hisup_extract3", "hisup_vote3"))):
        rows = [r for r in R if r["method"] == m and "trace" in r]
        cats, seedcats, gap = Counter(), {}, {}
        for r in rows:
            ev = generate(r["seed"])[2]; cs = [classify(e, ev) for e in r["trace"]]
            cats.update(cs); seedcats[r["seed"]] = [c for c in cs if not c.startswith("ok")]
            gap[r["seed"]] = r["total_cost"] - orc.get(r["seed"], np.nan)
        n = len(rows); c = np.array([cost[m][s] for s in sorted(gap)]); g = np.array([gap[s] for s in sorted(gap)])
        print(f"\n=== {m}  n={n}  cost {c.mean():.0f}  vs oracle {np.nanmean(g):+.0f}  vs POS "
              f"{np.mean([cost[m][s] - pos[s] for s in gap if s in pos]):+.0f}  abstained {np.mean([r.get('abstained', 0) for r in rows]):.2f}/run")
        print("message outcomes:", dict(cats.most_common()))
        tot = np.nansum(np.clip(g, 0, None))
        for kind in ["decoy_acted", "missed_", "wrong_action", "timing", "size", "duration"]:
            ss = [s for s, cs in seedcats.items() if any(kind in x for x in cs)]
            print(f"  seeds with {kind:<12}: {len(ss):2d}  share of positive gap {np.nansum([max(gap[s], 0) for s in ss]) / max(tot, 1e-9):.2f}")
        worst = sorted(gap, key=lambda s: -gap[s])[:5]
        print("  worst seeds:", [(s, round(gap[s]) if np.isfinite(gap[s]) else None, seedcats[s]) for s in worst])
        clean = [s for s in gap if not seedcats[s]]
        print(f"  seeds with NO message error: {len(clean)}, mean gap to oracle {np.mean([gap[s] for s in clean]) if clean else float('nan'):+.0f}")
    if s6_path:
        S = [json.loads(l) for l in open(s6_path)]
        for m in sorted({r["method"] for r in S if r["method"].startswith("orllm")}):
            rr = [r for r in S if r["method"] == m]
            print(f"\n=== {m} n={len(rr)} cost {np.mean([r['total_cost'] for r in rr]):.0f} fill {np.mean([r['fill'] for r in rr]):.3f} "
                  f"invalid {np.mean([r.get('invalid', 0) for r in rr]):.1f} overrides {np.mean([r.get('overrides', 0) for r in rr]):.1f}/208")

if __name__ == "__main__":
    main(*sys.argv[1:])
