"""Second-round experiments.
  python run_exp.py tune --scen hard                     # CPU: fixed POUT, shared POS, oracle on S6-hard
  python run_exp.py eval --scen hard                     # CPU methods
  python run_exp.py eval --scen hard --llm extract3 --model qwen3:4b
  python run_exp.py eval --scen s6 --llm flat --model qwen3:4b
  python run_exp.py summary --scen hard
Results append to <scen dir>/results.jsonl after every seed; finished (method, seed) pairs are skipped."""
import argparse, itertools, json, os, time
import numpy as np, pandas as pd
from env import BeerGame
from policies import POUT, run_policy
from metrics import episode_metrics, cvar
from supervisors import FixedSupervisor, SharedPOSSupervisor, OracleSupervisor
from supervisors_v3 import OracleHard, LLMExtractV3, FlatLLMPolicy
from supervisors_v4 import LLMExtractVote, ORLLMPolicy
from supervisors_v6 import LLMFilterVote
import scenario_text, scenario_text_hard, scenario_text_para

T, TRAIN, TEST, FILL = 52, range(0, 10), range(100, 130), 0.95
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
DIRS = {"s6": "s6_text_signals", "hard": "s6_hard_messages", "para": "s6_para_messages"}
# tuned on seeds 0-9 (local tuned_params.json); used when a fresh cloud session has no tuned file
DEFAULTS = {"s6": {"fixed": {"alpha": 0.05, "ss": 40}, "pos": {"alpha": 0.05, "ss": 24}, "oracle": {"alpha": 0.05, "ss": 24}},
            "hard": {"fixed": {"alpha": 0.05, "ss": 40}, "pos": {"alpha": 0.05, "ss": 30}, "oracle": {"alpha": 0.05, "ss": 24}}}
DEFAULTS["para"] = DEFAULTS["hard"]   # identical demand paths; only the wording differs

def paths(scen):
    out = os.path.join(ROOT, DIRS[scen]); os.makedirs(out, exist_ok=True)
    return out, os.path.join(out, "tuned_params.json"), os.path.join(out, "results.jsonl" if scen in ("hard", "para") else "results_round2.jsonl")

def gen(scen, seed): return {"hard": scenario_text_hard, "para": scenario_text_para}.get(scen, scenario_text).generate(seed, T)

def oracle_for(scen, ev): return OracleHard(ev, T) if scen in ("hard", "para") else OracleSupervisor(ev, T, mode="plan")

def episode(scen, seed, alpha, ss, make_sup, policy=None):
    d, feed, ev = gen(scen, seed); env = BeerGame(d)
    pol = policy(env, feed) if policy else POUT(alpha=alpha, safety_stock=ss)
    sup = make_sup(d, feed, ev) if make_sup else None
    log = run_policy(env, pol, sup)
    return episode_metrics(log, d), log, sup, pol

def tune(scen):
    out, P_PATH, _ = paths(scen); P = {}
    grid = list(itertools.product([0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0], [0, 4, 8, 12, 16, 20, 24, 30, 40, 50]))
    for key, mk in [("fixed", lambda d, f, e: FixedSupervisor()), ("pos", lambda d, f, e: SharedPOSSupervisor(T)),
                    ("oracle", lambda d, f, e: oracle_for(scen, e))]:
        g = []
        for a, s in grid:
            ms = [episode(scen, sd, a, s, mk)[0] for sd in TRAIN]
            g.append({"alpha": a, "ss": s, "cost": np.mean([m["total_cost"] for m in ms]),
                      "fill": np.mean([m["fill_rate_retailer"] for m in ms])})
        feas = [x for x in g if x["fill"] >= FILL] or [max(g, key=lambda x: x["fill"])]
        P[key] = min(feas, key=lambda x: x["cost"])
    json.dump(P, open(P_PATH, "w"), indent=1); print(json.dumps(P))

def done(R):
    return set() if not os.path.exists(R) else {(r["method"], r["seed"]) for r in map(json.loads, open(R))}

def record(R, method, seed, m, log, extra=None):
    with open(R, "a") as f:
        f.write(json.dumps({"method": method, "seed": seed, "total_cost": m["total_cost"], "fill": m["fill_rate_retailer"],
                            "bwr_cum": m["bwr_cum"].tolist(), "orders": log["order"].round(2).tolist(), **(extra or {})}) + "\n")

def evaluate(scen, llm_mode=None, model="qwen3:4b", repeat=0, temp=0.2, seeds=TEST, pv=1, maxtok=None, cap=200, budget=None):
    out, P_PATH, R = paths(scen); P = {**DEFAULTS[scen], **(json.load(open(P_PATH)) if os.path.exists(P_PATH) else {})}; D = done(R)
    if llm_mode is None:
        for name, key, mk in [("fixed_POUT", "fixed", lambda d, f, e: FixedSupervisor()),
                              ("pos_shared", "pos", lambda d, f, e: SharedPOSSupervisor(T)),
                              ("oracle", "oracle", lambda d, f, e: oracle_for(scen, e))]:
            for sd in seeds:
                if (name, sd) not in D:
                    m, log, _, _ = episode(scen, sd, P[key]["alpha"], P[key]["ss"], mk); record(R, name, sd, m, log)
        return
    from llm_client import OllamaClient
    llm = OllamaClient(model=model, temperature=temp, max_tokens=(maxtok or (200 if pv >= 3 else 60)) if llm_mode == "flat" else (maxtok or 300))
    name = f"{ {'extract3': 'hisup_extract3', 'vote': 'hisup_vote3', 'voten': 'hisup_vote3n', 'fvote': 'hisup_fvote3', 'orllm': 'orllm'}.get(llm_mode, 'flat_llm') }_{model.replace(':', '-')}_t{temp}" + (f"_r{repeat}" if repeat else "") + (f"_pv{pv}" if pv > 1 else "") + (f"_mt{maxtok}" if maxtok else "") + (f"_cap{cap:g}" if cap != 200 else "") + (f"_bud{budget:g}" if budget else "")
    for sd in seeds:
        if (name, sd) in D: continue
        u0, t0 = llm.usage(), time.time(); s = sd + 7919 * repeat
        if llm_mode == "extract3":
            m, log, sup, pol = episode(scen, sd, P["oracle"]["alpha"], P["oracle"]["ss"], lambda d, f, e: LLMExtractV3(llm, f, T, seed=s))
            extra = {"trace": sup.trace}
        elif llm_mode in ("vote", "voten"):
            m, log, sup, pol = episode(scen, sd, P["oracle"]["alpha"], P["oracle"]["ss"], lambda d, f, e: LLMExtractVote(llm, f, T, seed=s, names=llm_mode == "voten"))
            extra = {"trace": sup.trace, "abstained": sup.abstained}
        elif llm_mode == "fvote":
            m, log, sup, pol = episode(scen, sd, P["oracle"]["alpha"], P["oracle"]["ss"], lambda d, f, e: LLMFilterVote(llm, f, T, seed=s))
            extra = {"trace": sup.trace, "abstained": sup.abstained, "filtered": sup.filtered}
        elif llm_mode == "orllm":
            m, log, sup, pol = episode(scen, sd, 0, 0, None, policy=lambda env, f: ORLLMPolicy(
                llm, env, f, POUT(alpha=P["pos"]["alpha"], safety_stock=P["pos"]["ss"]), seed=s, cap=cap))
            extra = {"invalid": pol.invalid, "overrides": pol.overrides, "rec_vs_final": pol.trace}
        else:
            m, log, sup, pol = episode(scen, sd, 0, 0, None, policy=lambda env, f: FlatLLMPolicy(llm, env, f, seed=s, pv=pv, cap=cap, budget=budget))
            extra = {"invalid": pol.invalid, "invalid_kind": pol.invalid_kind}
        u1 = llm.usage()
        extra.update({"llm_calls": u1["calls"] - u0["calls"], "seconds": round(time.time() - t0, 1),
                      "tokens": u1["prompt_tokens"] + u1["output_tokens"] - u0["prompt_tokens"] - u0["output_tokens"],
                      "length_stops": u1["length_stops"] - u0["length_stops"]})
        record(R, name, sd, m, log, extra); print(name, sd, round(m["total_cost"]), round(m["fill_rate_retailer"], 3), "invalid", extra.get("invalid"), "len_stops", extra.get("length_stops"), "abst", extra.get("abstained"), "filt", extra.get("filtered"), "ovr", extra.get("overrides"), flush=True)

def summary(scen):
    out, _, R = paths(scen)
    rows = [json.loads(l) for l in open(R)]
    df = pd.DataFrame([{"method": r["method"], "seed": r["seed"], "cost": r["total_cost"], "fill": r["fill"],
                        "bwr": r["bwr_cum"][-1], "calls": r.get("llm_calls", 0)} for r in rows])
    s = df.groupby("method").agg(n=("seed", "count"), cost=("cost", "mean"), cvar95=("cost", cvar), fill=("fill", "mean"),
                                 bwr_factory=("bwr", "mean"), llm_calls=("calls", "mean"))
    s.to_csv(os.path.join(out, "summary_round2.csv")); print(s.round(3).to_string())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--scen", default="hard")
    ap.add_argument("--llm"); ap.add_argument("--model", default="qwen3:4b"); ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--temp", type=float, default=0.2); ap.add_argument("--pv", type=int, default=1); ap.add_argument("--seeds", default=""); ap.add_argument("--maxtok", type=int, default=None)
    ap.add_argument("--cap", type=float, default=200); ap.add_argument("--budget", type=float, default=None)
    a = ap.parse_args()
    if a.cmd == "tune": tune(a.scen)
    elif a.cmd == "summary": summary(a.scen)
    else:
        sd = TEST if not a.seeds else range(int(a.seeds.split('-')[0]), int(a.seeds.split('-')[1]) + 1)
        evaluate(a.scen, a.llm, a.model, a.repeat, a.temp, seeds=sd, pv=a.pv, maxtok=a.maxtok, cap=a.cap, budget=a.budget)
