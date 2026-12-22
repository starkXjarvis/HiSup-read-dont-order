"""Revision tables (Dec 2026): every reader replayed through both executors under the revised protocol.
  python revision_tables.py <results.jsonl[.gz]> ...       (S6-hard runs; S6-para runs are recognised by --para files)
Protocol: executors tuned on 60 training paths (params_train60_hard.json). Two views of the value of reading:
  'tuned' : no-text reference uses its own (no-text) parameters, readers use the text-tuned parameters;
  'fixed' : no-text reference uses the SAME text-tuned parameters as the readers (removes the tuning confound).
Outputs results/revision/table_readers.json (+ .md) and pairwise / per-seed files."""
import json, os, sys, math, collections
import numpy as np
import exec_compare as X, replay_plans as RP
from final_analysis import rebuild_v3, boot_ci, holm
from revision_cpu import sim
from metrics import cvar
from analyze_v4 import classify

OUT = os.path.join(X.OUT, "..", "revision"); os.makedirs(OUT, exist_ok=True)
P = json.load(open(os.path.join(OUT, "params_train60_hard.json")))
LABEL = {"hisup_vote3_qwen3-4b_t0.7": "Vote3 qwen3:4b", "hisup_vote3_qwen3-8b_t0.7": "Vote3 qwen3:8b",
         "hisup_extract3_qwen3-4b_t0.2": "Single read 4b (T=0.2)", "hisup_extract3_qwen3-4b_t0.7": "Single read 4b (T=0.7)",
         "hisup_extract3_qwen3-8b_t0.7": "Single read 8b (T=0.7)", "hisup_vote3_qwen3-1.7b_t0.7": "Vote3 qwen3:1.7b",
         "hisup_fvote3_qwen3-1.7b_t0.7": "Filter+Vote3 1.7b", "hisup_fvote3_qwen3-4b_t0.7": "Filter+Vote3 4b",
         "hisup_vote3_qwen3-4b_t0.7_r1": "Vote3 4b (repeat 1)", "hisup_vote3_qwen3-4b_t0.7_r2": "Vote3 4b (repeat 2)",
         "hisup_vote3_qwen3-4b_t0.7_r3": "Vote3 4b (repeat 3)", "hisup_vote3_qwen3-4b_t0.7_r4": "Vote3 4b (repeat 4)", "hisup_vote3_gemma3-4b_t0.7": "Vote3 gemma3:4b",
         "rule": "Rule-based reader"}

def load(paths):
    runs = collections.defaultdict(dict)                      # (scen, method) -> seed -> record
    for path in paths:
        scen = "para" if "para" in os.path.basename(path) else "hard"
        for l in RP.open_results(path):
            r = json.loads(l)
            if r.get("trace") and "plan_after" not in r["trace"][0] and "answer" in r["trace"][0]: rebuild_v3(r["trace"])
            if r.get("trace") and "plan_after" in r["trace"][0]: runs[(scen, r["method"])][r["seed"]] = r
    return runs

def errors(scen, rs):
    cats = collections.Counter(classify(e, X.gen(scen, s)[2]) for s in rs for e in rs[s]["trace"])
    return {"decoy_acted": cats["decoy_acted"], "missed": sum(v for k, v in cats.items() if k.startswith("missed")),
            "wrong_action": sum(v for k, v in cats.items() if k.startswith("wrong_action")),
            "numbers": sum(v for k, v in cats.items() if not k.startswith(("ok", "missed", "wrong", "decoy"))),
            "n_messages": sum(cats.values())}

_cache = {}
def ref(scen, ex, seeds, which):
    """no-text reference and oracle on given seeds; which = 'tuned' or 'fixed'."""
    key = (scen, ex, tuple(seeds), which)
    if key not in _cache:
        pb = P[ex]["none"] if which == "tuned" else P[ex]["perfect"]
        b = [sim(scen, s, ex, pb) for s in seeds]; o = [sim(scen, s, ex, P[ex]["perfect"], "oracle") for s in seeds]
        _cache[key] = (b, o)
    return _cache[key]

def row(name, scen, ex, seeds, res, which, err=None, calls=None):
    b, o = ref(scen, ex, seeds, which)
    c = np.array([x["cost"] for x in res]); bc = np.array([x["cost"] for x in b]); oc = np.array([x["cost"] for x in o])
    lo, hi = boot_ci(c, bc)
    return {"method": name, "scen": scen, "executor": ex, "view": which, "n": len(seeds), "seeds": f"{seeds[0]}-{seeds[-1]}",
            "cost": c.mean(), "tail": cvar(c), "fill": np.mean([x["fill"] for x in res]), "bwr": np.mean([x["bwr"] for x in res]),
            "ref_cost": bc.mean(), "ref_fill": np.mean([x["fill"] for x in b]), "oracle_cost": oc.mean(),
            "vs_ref": 100 * (c.mean() / bc.mean() - 1), "ci_lo": lo, "ci_hi": hi, "wins": int((c < bc).sum()),
            "p": X.wilcoxon(c, bc), "oracle_share": (bc.mean() - c.mean()) / (bc.mean() - oc.mean()) if bc.mean() != oc.mean() else float("nan"),
            "errors": err, "llm_calls": calls, "per_seed": c.tolist()}

if __name__ == "__main__":
    import rule_reader as RR
    runs = load(sys.argv[1:])
    for scen in ["hard", "para"]:                              # rule-based reader (no LLM), frozen before S6-para was written
        runs[(scen, "rule")] = {s: {"trace": RR.read_all(X.gen(scen, s)[1], X.T)} for s in range(100, 220)}
    rows = []
    for (scen, m), rs in sorted(runs.items()):
        seeds = sorted(rs)
        if m == "rule":
            have = {s for (sc, mm), r in runs.items() if sc == scen and mm != "rule" for s in r}
            seeds = sorted(set(range(100, 160)) | (have & set(range(160, 220))))
        blocks = [seeds] if not (seeds[0] < 160 <= seeds[-1]) else [[s for s in seeds if s < 160], [s for s in seeds if s >= 160]]
        for sd in blocks:
            err = errors(scen, {s: rs[s] for s in sd}); calls = float(np.mean([rs[s].get("llm_calls", 0) for s in sd]))
            for ex in ["inst", "ech"]:
                res = [sim(scen, s, ex, P[ex]["perfect"], rs[s]["trace"]) for s in sd]
                for which in ["tuned", "fixed"]:
                    rows.append(row(LABEL.get(m, m), scen, ex, sd, res, which, err, calls))
    for scen in ["hard", "para"]:
        for sd in [list(range(100, 160)), list(range(160, 220))]:
            if not any(r["scen"] == scen and r["seeds"] == f"{sd[0]}-{sd[-1]}" for r in rows): continue
            for ex in ["inst", "ech"]:
                b, o = ref(scen, ex, sd, "tuned")
                for which in ["tuned", "fixed"]:
                    rows.append(row("Oracle (perfect reading)", scen, ex, sd, o, which))
                    rows.append(row("No text (shared POS)", scen, ex, sd, ref(scen, ex, sd, which)[0], which))
    # Holm over the main family: S6-hard, seeds 100-159, readers + oracle, both executors, per view
    for which in ["tuned", "fixed"]:
        fam = [i for i, r in enumerate(rows) if r["view"] == which and r["scen"] == "hard" and r["seeds"] == "100-159"
               and not r["method"].startswith("No text") and r["n"] == 60]
        for i, a in zip(fam, holm(np.array([rows[i]["p"] for i in fam]))): rows[i]["p_holm"] = a
    json.dump(rows, open(os.path.join(OUT, "table_readers.json"), "w"), indent=1, default=float)
    with open(os.path.join(OUT, "table_readers.md"), "w") as f:
        f.write("| scen | seeds | view | method | exec | cost | tail | fill | BWR | ref | vs ref [95% CI] | wins | p | Holm | share |\n|" + "---|" * 15 + "\n")
        for r in sorted(rows, key=lambda r: (r["scen"], r["seeds"], r["view"], r["executor"], r["method"])):
            f.write(f"| {r['scen']} | {r['seeds']} | {r['view']} | {r['method']} | {r['executor']} | {r['cost']:.0f} | {r['tail']:.0f} | {r['fill']:.3f} | "
                    f"{r['bwr']:.2f} | {r['ref_cost']:.0f} | {r['vs_ref']:+.1f}% [{r['ci_lo']:+.1f}, {r['ci_hi']:+.1f}] | {r['wins']}/{r['n']} | "
                    f"{r['p']:.2g} | {r.get('p_holm', float('nan')):.2g} | {r['oracle_share']:.2f} |\n")
    print(open(os.path.join(OUT, "table_readers.md")).read())
