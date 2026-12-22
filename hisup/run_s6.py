"""Scenario S6 experiment (text-announced demand changes).

  python run_s6.py tune                      # CPU: tune fixed POUT, oracle and reactive (train seeds 0-9)
  python run_s6.py eval                      # CPU methods on test seeds 100-129
  python run_s6.py eval --llm extract        # HiSup-Extract (needs Ollama)
  python run_s6.py eval --llm direct         # HiSup-Direct  (needs Ollama)
  python run_s6.py summary

Every (method, seed) result is appended to results.jsonl as soon as it finishes; finished pairs are skipped,
so an interrupted Colab session can simply be re-run."""
import argparse, itertools, json, os, sys, time
import numpy as np, pandas as pd
from env import BeerGame
from policies import POUT, run_policy
from metrics import episode_metrics, cvar
from scenario_text import generate
from supervisors import (FixedSupervisor, OracleSupervisor, SharedPOSSupervisor, ReactiveSupervisor,
                         LLMExtractSupervisor, LLMDirectSupervisor)

T, TRAIN, TEST, FILL = 52, range(0, 10), range(100, 130), 0.95
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "s6_text_signals")
os.makedirs(OUT, exist_ok=True)
PARAMS, RESULTS = os.path.join(OUT, "tuned_params.json"), os.path.join(OUT, "results.jsonl")

def episode(seed, alpha, ss, make_sup):
    d, feed, events = generate(seed, T)
    pol = POUT(alpha=alpha, safety_stock=ss)
    sup = make_sup(d, feed, events)
    log = run_policy(BeerGame(d), pol, sup)
    return episode_metrics(log, d), log, sup

def score(seeds, alpha, ss, make_sup):
    ms = [episode(s, alpha, ss, make_sup)[0] for s in seeds]
    return np.mean([m["total_cost"] for m in ms]), np.mean([m["fill_rate_retailer"] for m in ms])

def best(grid):
    feas = [g for g in grid if g["fill"] >= FILL] or [max(grid, key=lambda g: g["fill"])]
    return min(feas, key=lambda g: g["cost"])

def tune():
    P = {}
    g = []
    for a, s in itertools.product([0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0], [0, 4, 8, 12, 16, 20, 24, 30, 40, 50]):
        c, f = score(TRAIN, a, s, lambda d, fd, ev: FixedSupervisor()); g.append({"alpha": a, "ss": s, "cost": c, "fill": f})
    P["fixed"] = best(g)
    g = []
    for a, s in itertools.product([0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0], [0, 4, 8, 12, 16, 20, 24, 30, 40, 50]):
        c, f = score(TRAIN, a, s, lambda d, fd, ev: OracleSupervisor(ev, T, mode="plan"))
        g.append({"alpha": a, "ss": s, "H": 4, "gain": 1.0, "cost": c, "fill": f})
    P["oracle"] = best(g)
    g = []
    for a, s in itertools.product([0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0], [0, 4, 8, 12, 16, 20, 24, 30, 40, 50]):
        c, f = score(TRAIN, a, s, lambda d, fd, ev: SharedPOSSupervisor(T))
        g.append({"alpha": a, "ss": s, "cost": c, "fill": f})
    P["pos"] = best(g)
    g = []
    for lo, hi, s in itertools.product([0.02, 0.05, 0.1], [0.2, 0.3, 0.5], [8, 12, 16, 20, 24, 30]):
        c, f = score(TRAIN, lo, s, lambda d, fd, ev, lo=lo, hi=hi: ReactiveSupervisor(lo, hi))
        g.append({"a_lo": lo, "a_hi": hi, "ss": s, "cost": c, "fill": f})
    P["reactive"] = best(g)
    json.dump(P, open(PARAMS, "w"), indent=1); print(json.dumps(P, indent=1))

def done_keys():
    if not os.path.exists(RESULTS): return set()
    return {(r["method"], r["seed"]) for r in map(json.loads, open(RESULTS))}

def record(method, seed, m, log, extra=None):
    row = {"method": method, "seed": seed, "total_cost": m["total_cost"],
           "fill": m["fill_rate_retailer"], "bwr_cum": m["bwr_cum"].tolist(),
           "orders": log["order"].round(2).tolist(), **(extra or {})}
    with open(RESULTS, "a") as f: f.write(json.dumps(row) + "\n")

def evaluate(llm_mode=None, model="qwen3:4b", tag=None, seeds=TEST, repeat=0, prompt="v1", think=False, temp=0.7):
    P = json.load(open(PARAMS)); done = done_keys()
    if llm_mode is None:
        specs = {
          "fixed_POUT": (P["fixed"]["alpha"], P["fixed"]["ss"], lambda d, fd, ev: FixedSupervisor()),
          "oracle": (P["oracle"]["alpha"], P["oracle"]["ss"],
                     lambda d, fd, ev: OracleSupervisor(ev, T, mode="plan")),
          "pos_shared": (P["pos"]["alpha"], P["pos"]["ss"], lambda d, fd, ev: SharedPOSSupervisor(T)),
          "reactive": (P["reactive"]["a_lo"], P["reactive"]["ss"],
                       lambda d, fd, ev: ReactiveSupervisor(P["reactive"]["a_lo"], P["reactive"]["a_hi"]))}
        for name, (a, s, mk) in specs.items():
            for seed in seeds:
                if (name, seed) in done: continue
                m, log, _ = episode(seed, a, s, mk); record(name, seed, m, log)
        return
    from llm_client import OllamaClient
    llm = OllamaClient(model=model, max_tokens=1500 if think else 300, think=think, temperature=temp)
    name = tag or (f"hisup_{llm_mode}_{model.replace(':', '-')}" + (f"_{prompt}" if prompt != "v1" else "")
                   + ("_think" if think else "") + (f"_t{temp}" if temp != 0.7 else "") + (f"_r{repeat}" if repeat else ""))
    o = P["oracle"]
    for seed in seeds:
        if (name, seed) in done: continue
        u0 = llm.usage()
        if llm_mode == "extract":
            mk = lambda d, fd, ev: LLMExtractSupervisor(llm, fd, T, o["H"], o["gain"], o["ss"], seed=seed + 7919 * repeat, prompt=prompt)
            a, s = o["alpha"], o["ss"]
        else:
            mk = lambda d, fd, ev: LLMDirectSupervisor(llm, fd, K=4, seed=seed + 7919 * repeat)
            a, s = P["pos"]["alpha"], P["pos"]["ss"]
        t0 = time.time(); m, log, sup = episode(seed, a, s, mk); u1 = llm.usage()
        record(name, seed, m, log, {"llm_calls": u1["calls"] - u0["calls"],
               "tokens": (u1["prompt_tokens"] + u1["output_tokens"]) - (u0["prompt_tokens"] + u0["output_tokens"]),
               "seconds": round(time.time() - t0, 1), "trace": sup.trace})
        print(name, seed, round(m["total_cost"]), round(m["fill_rate_retailer"], 3), flush=True)

def summary():
    rows = [json.loads(l) for l in open(RESULTS)]
    df = pd.DataFrame([{k: r[k] for k in ("method", "seed", "total_cost", "fill")} |
                       {"bwr_factory": r["bwr_cum"][-1], "llm_calls": r.get("llm_calls", 0)} for r in rows])
    s = df.groupby("method").agg(n=("seed", "count"), cost_mean=("total_cost", "mean"), cost_sd=("total_cost", "std"),
                                 cost_cvar95=("total_cost", cvar), fill=("fill", "mean"),
                                 bwr_factory=("bwr_factory", "mean"), llm_calls=("llm_calls", "mean"))
    s.to_csv(os.path.join(OUT, "summary.csv")); print(s.round(3).to_string())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--llm")
    ap.add_argument("--model", default="qwen3:4b"); ap.add_argument("--repeat", type=int, default=0); ap.add_argument("--prompt", default="v1")
    ap.add_argument("--think", action="store_true"); ap.add_argument("--temp", type=float, default=0.7)
    a = ap.parse_args()
    {"tune": tune, "summary": summary}.get(a.cmd, lambda: evaluate(a.llm, a.model, repeat=a.repeat, prompt=a.prompt, think=a.think, temp=a.temp))()
