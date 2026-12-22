"""Task 2.17 sensitivity (CPU, no LLM): does the value of reading text and the executor ranking hold when the
environment changes? S6-hard demand/events; readers: none (shared POS), perfect (oracle), simulated 4b-like errors.
Each setting is re-tuned on seeds 0-9 (fill >= 95%) and tested on seeds 100-159."""
import itertools, json, os
import numpy as np
from env import BeerGame
from policies import POUT, run_policy
from executors import EchelonPOUT, run_echelon
from metrics import episode_metrics
import scenario_text_hard as H
import exec_compare as X

SETTINGS = {  # name: (env kwargs, demand noise sd)
    "base (b/h=2, ship 2, sd 1.5)": ({}, 1.5),
    "b/h=1": ({"b": 0.5}, 1.5),
    "b/h=4": ({"b": 2.0}, 1.5),
    "b/h=9": ({"b": 4.5}, 1.5),
    "ship lead 1": ({"ship_lead": 1}, 1.5),
    "ship lead 3": ({"ship_lead": 3}, 1.5),
    "demand noise sd 3": ({}, 3.0),
}
READ = {"none": None, "perfect": "perfect", "sim_4b": X.READERS["sim_4b"]}

def run(sd, execu, a, s, th, level, kw, noise):
    H.BASE_SD = noise
    d, feed, ev = H.generate(sd, X.T); env = BeerGame(d, **kw); rd = X.Reader("hard", ev, feed, level, sd)
    Ls = kw.get("order_lead", 1) + kw.get("ship_lead", 2)
    sup = lambda obs, env, pol: pol.set_plan(rd.plan(obs["t"]))
    log = run_policy(env, POUT(alpha=a, safety_stock=s, lead=Ls), sup) if execu == "inst" else \
          run_echelon(env, EchelonPOUT(alpha=a, safety_stock=s, theta=th, stage_lead=Ls), sup)
    m = episode_metrics(log, d); return m["total_cost"], m["fill_rate_retailer"]

def tune(execu, level, kw, noise):
    best = None
    for a, s, th in X.GRID[execu]:
        r = [run(sd, execu, a, s, th, level, kw, noise) for sd in X.TRAIN]
        c, f = np.mean([x[0] for x in r]), np.mean([x[1] for x in r])
        cand = (f < X.FILL, c, a, s, th)
        if best is None or cand < best: best = cand
    return best[2:]

if __name__ == "__main__":
    rows = []
    for name, (kw, noise) in SETTINGS.items():
        res = {}
        for ex in ["inst", "ech"]:
            pn, pp = tune(ex, None, kw, noise), tune(ex, "perfect", kw, noise)
            for rn, lv in READ.items():
                p = pn if rn == "none" else pp
                res[(ex, rn)] = np.array([run(sd, ex, *p, lv, kw, noise) for sd in X.TEST])
        base_inst = res[("inst", "none")][:, 0].mean()
        for (ex, rn), r in res.items():
            c, b = r[:, 0], res[(ex, "none")][:, 0]
            rows.append({"setting": name, "executor": ex, "reader": rn, "cost": round(c.mean(), 1), "fill": round(r[:, 1].mean(), 3),
                         "vs_pos_same_exec": round(100 * (c.mean() / b.mean() - 1), 1), "vs_inst_pos": round(100 * (c.mean() / base_inst - 1), 1),
                         "p": round(X.wilcoxon(c, b), 4) if rn != "none" else None})
        print(name, flush=True)
        for r in rows[-6:]: print("   ", r, flush=True)
    H.BASE_SD = 1.5
    json.dump(rows, open(os.path.join(X.OUT, "sensitivity_hard.json"), "w"), indent=1)
