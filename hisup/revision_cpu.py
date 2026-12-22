"""Revision analyses that need no GPU (Dec 2026).
  python revision_cpu.py
Writes results/revision/revision_cpu.json with:
  same_params   text vs no text with IDENTICAL executor parameters (oracle-tuned and POS-tuned)
  cap           order cap 60 vs 200 for shared POS, oracle and Vote3 4b (and how often the cap binds)
  equivalence   paired Vote3 4b vs oracle: 90% bootstrap CI of the cost ratio, smallest TOST margin supported
  rule_reader   rule-based reader on S6-hard and on held-out phrasings (S6-para), both executors
"""
import json, os, math, collections
import numpy as np
import exec_compare as X, replay_plans as RP, rule_reader as RR
from final_analysis import boot_ci, holm
from env import BeerGame
from policies import POUT, run_policy
from executors import EchelonPOUT, run_echelon
from metrics import episode_metrics, cvar
from analyze_v4 import classify

OUT = os.path.join(X.OUT, "..", "revision"); os.makedirs(OUT, exist_ok=True)
P = json.load(open(os.path.join(X.OUT, "exec_compare_hard.json")))["params"]
SEEDS = list(range(100, 160))
FINAL = os.path.join(X.OUT, "..", "final", "final_results.jsonl.gz")

def sim(scen, sd, ex, p, plan="none", cap=60.0, full=False):
    """plan: 'none' (shared POS), 'oracle', a trace (list with plan_after) or a callable t -> M."""
    d, feed, ev = X.gen(scen, sd); env = BeerGame(d)
    if plan == "none": pf = lambda t: np.ones(X.T + 12)
    elif plan == "oracle":
        rd = X.Reader(scen, ev, feed, "perfect", sd); pf = rd.plan
    elif callable(plan): pf = plan
    else: pf = RP.plan_fn(plan)
    sup = lambda o, e, pol: pol.set_plan(pf(o["t"]))
    if ex == "inst": log = run_policy(env, POUT(alpha=p["alpha"], safety_stock=p["ss"], order_cap=cap), sup)
    else: log = run_echelon(env, EchelonPOUT(alpha=p["alpha"], safety_stock=p["ss"], theta=p["theta"], order_cap=cap), sup)
    m = episode_metrics(log, d)
    r = {"cost": m["total_cost"], "fill": m["fill_rate_retailer"], "bwr": float(m["bwr_cum"][-1])}
    if full: r["orders"] = log["order"]
    return r

def summ(c, b, name):
    c, b = np.asarray(c), np.asarray(b); lo, hi = boot_ci(c, b)
    return {"name": name, "n": len(c), "cost": c.mean(), "base": b.mean(), "vs_base_pct": 100 * (c.mean() / b.mean() - 1),
            "ci": [lo, hi], "wins": int((c < b).sum()), "p": X.wilcoxon(c, b)}

def load_runs(path=FINAL):
    runs = collections.defaultdict(dict)
    for l in RP.open_results(path):
        r = json.loads(l)
        if r.get("trace") and "plan_after" in r["trace"][0]: runs[r["method"]][r["seed"]] = r
    return runs

if __name__ == "__main__":
    res = {}
    runs = load_runs(); V = runs["hisup_vote3_qwen3-4b_t0.7"]
    # ---- 1. same parameters: text on/off with identical executor settings
    sp = []
    for ex in ["inst", "ech"]:
        for key in ["perfect", "none"]:
            p = P[ex][key]
            b = [sim("hard", s, ex, p)["cost"] for s in SEEDS]
            o = [sim("hard", s, ex, p, "oracle")["cost"] for s in SEEDS]
            v = [sim("hard", s, ex, p, V[s]["trace"])["cost"] for s in SEEDS]
            sp.append({"executor": ex, "params": key, "param_values": p, "pos": np.mean(b),
                       "oracle": summ(o, b, "oracle"), "vote3_4b": summ(v, b, "vote3_4b")})
    res["same_params"] = sp
    # ---- 2. order cap
    cp = []
    for ex in ["inst", "ech"]:
        for cap in [60.0, 200.0, 1e9]:
            rows = {}
            for nm, pk, pl in [("pos", "none", "none"), ("oracle", "perfect", "oracle"), ("vote3_4b", "perfect", None)]:
                rr = [sim("hard", s, ex, P[ex][pk], V[s]["trace"] if pl is None else pl, cap=cap, full=True) for s in SEEDS]
                rows[nm] = {"cost": np.mean([r["cost"] for r in rr]), "fill": np.mean([r["fill"] for r in rr]),
                            "max_order": float(max(r["orders"].max() for r in rr)),
                            "share_weeks_at_cap60": float(np.mean([(r["orders"] >= 60 - 1e-9).mean() for r in rr])),
                            "per_seed": [r["cost"] for r in rr]}
            rows["vote3_vs_pos"] = summ(rows["vote3_4b"]["per_seed"], rows["pos"]["per_seed"], "vote3 vs pos")
            for v in rows.values(): v.pop("per_seed", None)
            cp.append({"executor": ex, "cap": cap, **rows})
    res["cap"] = cp
    # ---- 3. equivalence Vote3 4b vs oracle (echelon and installation)
    eq = []
    rng = np.random.default_rng(1)
    for ex in ["ech", "inst"]:
        p = P[ex]["perfect"]
        v = np.array([sim("hard", s, ex, p, V[s]["trace"])["cost"] for s in SEEDS])
        o = np.array([sim("hard", s, ex, p, "oracle")["cost"] for s in SEEDS])
        idx = rng.integers(0, 60, (10000, 60)); ratio = 100 * (v[idx].mean(1) / o[idx].mean(1) - 1)
        lo90, hi90 = np.percentile(ratio, [5, 95]); lo95, hi95 = np.percentile(ratio, [2.5, 97.5])
        eq.append({"executor": ex, "vote3": v.mean(), "oracle": o.mean(), "diff_pct": 100 * (v.mean() / o.mean() - 1),
                   "ci90": [lo90, hi90], "ci95": [lo95, hi95], "tost_min_margin_pct": max(abs(lo90), abs(hi90)),
                   "p_wilcoxon": X.wilcoxon(v, o),
                   "oracle_gain_pct_of_oracle": 100 * (np.mean([sim("hard", s, ex, P[ex]["none"])["cost"] for s in SEEDS]) / o.mean() - 1)})
    res["equivalence"] = eq
    # ---- 4. rule-based reader on S6-hard and S6-para
    rr = []
    for scen in ["hard", "para"]:
        traces = {s: RR.read_all(X.gen(scen, s)[1], X.T) for s in SEEDS}
        cats = collections.Counter(classify(e, X.gen(scen, s)[2]) for s in SEEDS for e in traces[s])
        err = {"decoy_acted": cats["decoy_acted"], "missed": sum(v for k, v in cats.items() if k.startswith("missed")),
               "wrong_action": sum(v for k, v in cats.items() if k.startswith("wrong_action")),
               "numbers": sum(v for k, v in cats.items() if not k.startswith(("ok", "missed", "wrong", "decoy"))),
               "n_messages": sum(cats.values())}
        for ex in ["inst", "ech"]:
            b = [sim(scen, s, ex, P[ex]["none"]) for s in SEEDS]
            o = [sim(scen, s, ex, P[ex]["perfect"], "oracle") for s in SEEDS]
            c = [sim(scen, s, ex, P[ex]["perfect"], traces[s]) for s in SEEDS]
            bc, oc, cc = [x["cost"] for x in b], [x["cost"] for x in o], [x["cost"] for x in c]
            rr.append({"scen": scen, "executor": ex, "errors": err, "pos": np.mean(bc), "oracle": np.mean(oc),
                       "rule": summ(cc, bc, "rule"), "fill": np.mean([x["fill"] for x in c]), "bwr": np.mean([x["bwr"] for x in c]),
                       "tail": cvar(cc), "oracle_share": (np.mean(bc) - np.mean(cc)) / (np.mean(bc) - np.mean(oc))})
    res["rule_reader"] = rr
    json.dump(res, open(os.path.join(OUT, "revision_cpu.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))
