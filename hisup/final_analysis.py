"""Final paper analysis (Step 5). Reads the raw LLM result files (traces with weekly plans), replays every run through
both executors, adds CPU baselines, and writes paper tables + figures to results/final/.
  python final_analysis.py <results.jsonl> [<results2.jsonl> ...]"""
import json, sys, os, collections, math
import numpy as np
import exec_compare as X, replay_plans as RP
from analyze_v4 import classify
from scenario_text_hard import generate
from env import BeerGame
from policies import POUT, run_policy
from executors import EchelonPOUT, run_echelon
from metrics import episode_metrics

OUT = os.path.join(X.OUT, "..", "final"); os.makedirs(OUT, exist_ok=True)
P = json.load(open(os.path.join(X.OUT, "exec_compare_hard.json")))["params"]
SEEDS = list(range(100, 160))
LABEL = {"hisup_vote3_qwen3-4b_t0.7": "Vote3 qwen3:4b", "hisup_vote3_qwen3-8b_t0.7": "Vote3 qwen3:8b",
         "hisup_extract3_qwen3-4b_t0.2": "Single read 4b (T=0.2)", "hisup_extract3_qwen3-4b_t0.7": "Single read 4b (T=0.7)",
         "hisup_extract3_qwen3-8b_t0.7": "Single read 8b (T=0.7)", "hisup_vote3_qwen3-1.7b_t0.7": "Vote3 qwen3:1.7b",
         "hisup_fvote3_qwen3-1.7b_t0.7": "Filter+vote3 1.7b", "hisup_fvote3_qwen3-4b_t0.7": "Filter+vote3 4b",
         "hisup_vote3_qwen3-4b_t0.7_r1": "Vote3 4b (repeat run)"}

def rebuild_v3(trace, T=52):
    """Single-read (LLMExtractV3) traces store only the answers: re-apply the same update rule to recover plan_after."""
    plan, nid = {}, 0
    for e in trace:
        ans, t = e.get("answer"), e["week"]; a = ans.get("action") if isinstance(ans, dict) else None
        try:
            if a in ("new", "update"):
                ev = {"start": int(np.clip(ans["start_week"], t, T + 10)), "duration": int(np.clip(ans["duration_weeks"], 1, 12)),
                      "pct": float(np.clip(ans["demand_change_pct"], -90, 200))}
                if a == "update" and ans["event_id"] in plan: plan[ans["event_id"]] = ev
                else: plan[nid] = ev; nid += 1
            elif a == "cancel" and ans["event_id"] in plan: del plan[ans["event_id"]]
        except (KeyError, TypeError, ValueError): pass
        e["plan_after"] = {int(i): dict(v) for i, v in plan.items()}
    return trace

def full_metrics(sd, ex, p, plan=None, level=None):
    d, feed, ev = X.gen("hard", sd); env = BeerGame(d)
    if plan is not None: pf = RP.plan_fn(plan); sup = lambda o, e, pol: pol.set_plan(pf(o["t"]))
    else: rd = X.Reader("hard", ev, feed, level, sd); sup = lambda o, e, pol: pol.set_plan(rd.plan(o["t"]))
    log = run_policy(env, POUT(alpha=p["alpha"], safety_stock=p["ss"]), sup) if ex == "inst" else \
          run_echelon(env, EchelonPOUT(alpha=p["alpha"], safety_stock=p["ss"], theta=p["theta"]), sup)
    m = episode_metrics(log, d); return m["total_cost"], m["fill_rate_retailer"], float(m["bwr_cum"][-1])

def boot_ci(c, b, n=4000, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng  # fresh stream per comparison: CIs do not depend on call order
    idx = rng.integers(0, len(c), (n, len(c)))
    r = 100 * (c[idx].mean(1) / b[idx].mean(1) - 1); return np.percentile(r, [2.5, 97.5])

def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); m = len(ps); run = 0
    for i, k in enumerate(order): run = max(run, min(1, (m - i) * ps[k])); adj[k] = run
    return adj

if __name__ == "__main__":
    runs = collections.defaultdict(dict)
    for path in sys.argv[1:]:
        for l in RP.open_results(path):
            r = json.loads(l)
            if r.get("trace") and "plan_after" not in r["trace"][0] and "answer" in r["trace"][0]: rebuild_v3(r["trace"])
            if r.get("trace") and "plan_after" in r["trace"][0]: runs[r["method"]][r["seed"]] = r
    rows, perseed = [], {}
    base = {ex: np.array([full_metrics(s, ex, P[ex]["none"], level=None) for s in SEEDS]) for ex in ["inst", "ech"]}
    orac = {ex: np.array([full_metrics(s, ex, P[ex]["perfect"], level="perfect") for s in SEEDS]) for ex in ["inst", "ech"]}
    def add(name, ex, arr, seeds, err=None, calls=None):
        ix = [SEEDS.index(s) for s in seeds]; b = base[ex][ix, 0]; o = orac[ex][ix, 0]; c = arr[:, 0]
        lo, hi = boot_ci(c, b)
        rows.append({"method": name, "executor": ex, "n": len(seeds), "seeds": f"{seeds[0]}-{seeds[-1]}", "cost": c.mean(),
                     "cvar2": np.sort(c)[-max(2, math.ceil(.05 * len(c))):].mean(), "fill": arr[:, 1].mean(), "bwr": arr[:, 2].mean(),
                     "vs_pos": 100 * (c.mean() / b.mean() - 1), "ci_lo": lo, "ci_hi": hi, "wins": int((c < b).sum()),
                     "p": X.wilcoxon(c, b) if name != "Shared POS" else np.nan,
                     "oracle_share": (b.mean() - c.mean()) / (b.mean() - o.mean()) if name not in ("Shared POS",) else np.nan,
                     "errors": err, "llm_calls": calls})
        perseed[(name, ex)] = dict(zip(seeds, c))
    for ex in ["inst", "ech"]:
        add("Shared POS", ex, base[ex], SEEDS); add("Oracle (perfect reading)", ex, orac[ex], SEEDS)
    for m, rs in sorted(runs.items()):
        seeds = sorted(rs); name = LABEL.get(m, m)
        cats = collections.Counter(classify(e, generate(s)[2]) for s in seeds for e in rs[s]["trace"])
        err = {"decoy_acted": cats["decoy_acted"], "missed": sum(v for k, v in cats.items() if k.startswith("missed")),
               "wrong_action": sum(v for k, v in cats.items() if k.startswith("wrong_action")),
               "numbers": sum(v for k, v in cats.items() if not k.startswith(("ok", "missed", "wrong", "decoy")))}
        calls = np.mean([rs[s].get("llm_calls", 0) for s in seeds])
        for ex in ["inst", "ech"]:
            pp = P[ex]["perfect"]
            add(name, ex, np.array([full_metrics(s, ex, pp, plan=rs[s]["trace"]) for s in seeds]), seeds, err, calls)
    # Holm correction over the main LLM-vs-POS tests (both executors)
    llm = [i for i, r in enumerate(rows) if r["method"] not in ("Shared POS",)]
    adj = holm(np.array([rows[i]["p"] for i in llm]))
    for i, a in zip(llm, adj): rows[i]["p_holm"] = a
    json.dump(rows, open(os.path.join(OUT, "table_main.json"), "w"), indent=1, default=float)
    with open(os.path.join(OUT, "table_main.md"), "w") as f:
        f.write("| Method | Executor | n | Cost | cvar | Fill | BWR fac | vs shared POS [95% CI] | wins | p | p (Holm) | share of oracle gain | LLM calls/run |\n|" + "---|" * 13 + "\n")
        for r in rows:
            f.write(f"| {r['method']} | {r['executor']} | {r['n']} | {r['cost']:,.0f} | {r['cvar2']:,.0f} | {r['fill']:.3f} | {r['bwr']:.2f} | "
                    f"{r['vs_pos']:+.1f}% [{r['ci_lo']:+.1f}, {r['ci_hi']:+.1f}] | {r['wins']}/{r['n']} | "
                    + ("-" if np.isnan(r['p']) else f"{r['p']:.4f}") + " | " + (f"{r.get('p_holm', float('nan')):.4f}" if 'p_holm' in r else "-") + " | "
                    + ("-" if np.isnan(r['oracle_share']) else f"{r['oracle_share']:.2f}") + " | " + (f"{r['llm_calls']:.0f}" if r['llm_calls'] else "0") + " |\n")
    # pairwise: vote3 vs single read (same model, T=0.7), and vote3 vs oracle
    pw = []
    for ex in ["inst", "ech"]:
        for a, b in [("Vote3 qwen3:4b", "Single read 4b (T=0.7)"), ("Vote3 qwen3:8b", "Single read 8b (T=0.7)"),
                     ("Vote3 qwen3:4b", "Oracle (perfect reading)"), ("Vote3 qwen3:4b", "Vote3 qwen3:8b")]:
            if (a, ex) in perseed and (b, ex) in perseed:
                s = sorted(set(perseed[(a, ex)]) & set(perseed[(b, ex)]))
                ca = np.array([perseed[(a, ex)][x] for x in s]); cb = np.array([perseed[(b, ex)][x] for x in s])
                pw.append({"executor": ex, "a": a, "b": b, "n": len(s), "mean_a": ca.mean(), "mean_b": cb.mean(),
                           "diff_pct": 100 * (ca.mean() / cb.mean() - 1), "p": X.wilcoxon(ca, cb)})
    json.dump(pw, open(os.path.join(OUT, "pairwise.json"), "w"), indent=1, default=float)
    # extraction run-to-run variance (vote3 4b repeat r0 vs r1)
    rep = {}
    m0, m1 = "hisup_vote3_qwen3-4b_t0.7", "hisup_vote3_qwen3-4b_t0.7_r1"
    if m1 in runs:
        s = sorted(set(runs[m0]) & set(runs[m1]))
        same = [runs[m0][x]["trace"][-1]["plan_after"] == runs[m1][x]["trace"][-1]["plan_after"] for x in s]
        same_all = [all(json.dumps(RP.plan_fn(runs[m0][x]["trace"])(t).tolist()) == json.dumps(RP.plan_fn(runs[m1][x]["trace"])(t).tolist()) for t in range(52)) for x in s]
        for ex in ["inst", "ech"]:
            pp = P[ex]["perfect"]
            c0 = np.array([full_metrics(x, ex, pp, plan=runs[m0][x]["trace"])[0] for x in s]); c1 = np.array([full_metrics(x, ex, pp, plan=runs[m1][x]["trace"])[0] for x in s])
            pair = np.vstack([c0, c1]); cv = pair.std(0, ddof=1) / pair.mean(0)
            rep[ex] = {"n": len(s), "mean_r0": c0.mean(), "mean_r1": c1.mean(), "mean_abs_diff": np.abs(c0 - c1).mean(),
                       "mean_run_to_run_cv_pct": 100 * cv.mean(), "max_cv_pct": 100 * cv.max()}
        rep["identical_final_plan_share"] = float(np.mean(same)); rep["identical_weekly_plans_share"] = float(np.mean(same_all))
    json.dump(rep, open(os.path.join(OUT, "extraction_variance.json"), "w"), indent=1, default=float)
    print(open(os.path.join(OUT, "table_main.md")).read()); print(json.dumps(pw, indent=0, default=float)); print(json.dumps(rep, default=float))
