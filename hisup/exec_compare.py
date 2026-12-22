"""Task 2.16: compare Tier-3 executors (installation plan-POUT vs echelon POUT) on S6 / S6-hard, no LLM.
Readers: none (shared POS), perfect (oracle), and simulated imperfect readers with the error types found in round 3."""
import itertools, json, math, os, sys
import numpy as np
from env import BeerGame
from policies import POUT, run_policy
from executors import EchelonPOUT, run_echelon
from metrics import episode_metrics
import scenario_text_hard as H, scenario_text as S6, scenario_text_para as PARA
from scenario_text import expected_level, BASE_MU

T, TRAIN, FILL = 52, range(0, 10), 0.95
TEST = list(range(100, 160))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "executor_compare")
os.makedirs(OUT, exist_ok=True)

def gen(scen, sd): return {"hard": H, "para": PARA}.get(scen, S6).generate(sd, T)

def known(scen, events, t):
    if scen in ("hard", "para"): return H.known_events(events, t)
    return [{"start": e["start"], "duration": e["duration"], "pct": e["pct"]} for e in events if e["released"] <= t]

class Reader:
    """level None = no text (plan of ones); 'perfect' = oracle; dict = simulated imperfect reader."""
    def __init__(self, scen, events, feed, level, seed):
        self.scen, self.events, self.level = scen, events, level
        self.fake = []; self.pert = {}
        if isinstance(level, dict):
            r = np.random.default_rng(777_000 + seed)
            for i, e in enumerate(events):
                self.pert[i] = {"dpct": r.normal(0, level["sd_pct"]), "dstart": int(r.choice([-1, 1])) if r.random() < level["p_time"] else 0,
                                "overwrite": r.random() < level["p_nu"]}
            for m in feed:
                if not m["real"] and r.random() < level["p_decoy"]:
                    self.fake.append({"release": m["week"], "start": m["week"] + int(r.integers(2, 5)), "duration": int(r.integers(3, 6)),
                                      "pct": float(r.choice([-40, 50, 60]))})
    def plan(self, t):
        if self.level is None: return np.ones(T + 12)
        ev = known(self.scen, self.events, t)
        if isinstance(self.level, dict):
            ks = known(self.scen, self.events, t); out = []
            # map known events back to ids in release order
            ids = [i for i, e in enumerate(self.events) if (e["released"] <= t)
                   and not (self.scen in ("hard", "para") and H.known_events([e], t) == [])]
            for i, e in zip(ids, ks):
                p = self.pert[i]; e = dict(e); e["pct"] += p["dpct"]; e["start"] += p["dstart"]
                if p["overwrite"] and out: out[-1] = e          # new treated as update of the previous event
                else: out.append(e)
            ev = out + [f for f in self.fake if f["release"] <= t]
        return expected_level(ev, T) / BASE_MU

def run(scen, sd, execu, alpha, ss, level, theta=0.3):
    d, feed, ev = gen(scen, sd); env = BeerGame(d); rd = Reader(scen, ev, feed, level, sd)
    sup = lambda obs, env, pol: pol.set_plan(rd.plan(obs["t"]))
    if execu == "inst":
        log = run_policy(env, POUT(alpha=alpha, safety_stock=ss), sup)
    else:
        log = run_echelon(env, EchelonPOUT(alpha=alpha, safety_stock=ss, theta=theta), sup)
    m = episode_metrics(log, d)
    return m["total_cost"], m["fill_rate_retailer"], m["bwr_cum"][-1]

# Safety-stock ranges extended in Dec 2026, when the fill rate was corrected to count only shipments beyond the
# carried-over backlog (immediate fill); reaching 95% immediate fill needs larger safety stocks.
GRID = {"inst": list(itertools.product([0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0], [0, 8, 16, 24, 30, 40, 50, 60, 70, 80, 90, 100, 120], [0.3])),
        "ech": list(itertools.product([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0], [0, 4, 8, 12, 16, 20, 24, 30, 40, 50, 60], [0.1, 0.3]))}

def tune(scen, execu, level):
    best = None
    for a, s, th in GRID[execu]:
        r = [run(scen, sd, execu, a, s, level, th) for sd in TRAIN]
        c, f = np.mean([x[0] for x in r]), np.mean([x[1] for x in r])
        cand = (f < FILL, c, a, s, th)
        if best is None or cand < best: best = cand
    return {"alpha": best[2], "ss": best[3], "theta": best[4], "train_cost": round(best[1], 1), "train_fill_ok": not best[0]}

def wilcoxon(x, y):
    d = np.asarray(x) - np.asarray(y); d = d[d != 0]; n = len(d)
    if n == 0: return 1.0
    a = np.abs(d); order = a.argsort(); ranks = np.empty(n); ranks[order] = np.arange(1, n + 1)
    for v in np.unique(a): ranks[a == v] = ranks[a == v].mean()
    w = ranks[d > 0].sum(); mu = n * (n + 1) / 4; sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (w - mu) / sd; return math.erfc(abs(z) / math.sqrt(2))

READERS = {"none": None, "perfect": "perfect",
           "sim_4b": {"sd_pct": 15, "p_time": 0.15, "p_nu": 0.10, "p_decoy": 0.0},
           "sim_8b": {"sd_pct": 10, "p_time": 0.10, "p_nu": 0.20, "p_decoy": 0.03},
           "sim_1.7b": {"sd_pct": 25, "p_time": 0.25, "p_nu": 0.20, "p_decoy": 0.60}}

if __name__ == "__main__":
    scen = sys.argv[1] if len(sys.argv) > 1 else "hard"
    res, params = {}, {}
    for ex in ["inst", "ech"]:
        params[ex] = {"none": tune(scen, ex, None), "perfect": tune(scen, ex, "perfect")}
        print(scen, ex, params[ex], flush=True)
        for rn, lv in READERS.items():
            p = params[ex]["none" if rn == "none" else "perfect"]      # readers use the oracle-tuned params (as the LLM methods do)
            res[(ex, rn)] = [run(scen, sd, ex, p["alpha"], p["ss"], lv, p["theta"]) for sd in TEST]
    rows = []
    for (ex, rn), r in res.items():
        c = np.array([x[0] for x in r]); base = np.array([x[0] for x in res[(ex, "none")]])
        for lab, idx in [("100-129", slice(0, 30)), ("130-159", slice(30, 60)), ("all60", slice(0, 60))]:
            cc, bb = c[idx], base[idx]
            rows.append({"scen": scen, "executor": ex, "reader": rn, "seeds": lab, "cost": round(cc.mean(), 1),
                         "cvar2": round(np.sort(cc)[-2:].mean(), 1), "fill": round(np.mean([x[1] for x in r][idx]), 3),
                         "bwr_factory": round(np.mean([x[2] for x in r][idx]), 2),
                         "vs_pos_same_exec": round(100 * (cc.mean() / bb.mean() - 1), 1),
                         "wins": int((cc < bb).sum()), "p": round(wilcoxon(cc, bb), 4) if rn != "none" else None})
    json.dump({"params": params, "rows": rows}, open(os.path.join(OUT, f"exec_compare_{scen}.json"), "w"), indent=1)
    with open(os.path.join(OUT, f"exec_compare_{scen}_perseed.jsonl"), "w") as f:
        for (ex, rn), r in res.items():
            for sd, x in zip(TEST, r): f.write(json.dumps({"executor": ex, "reader": rn, "seed": sd, "cost": x[0], "fill": x[1], "bwr": x[2]}) + "\n")
    for r in rows: print(r)
