"""Tier-1 supervisors. Each is a callable sup(obs, env, policy) that may change policy parameters.

FixedSupervisor      -- does nothing (tuned fixed POUT)
OracleSupervisor     -- knows the true announced events (upper bound for information use)
ReactiveSupervisor   -- switches alpha on observed trend / backlog (no text)
LLMExtractSupervisor -- HiSup-Extract: LLM reads each new message and returns a structured event
                        (relevant?, start, duration, % change); a deterministic pre-positioning rule
                        (same as the oracle's) turns the belief into safety stock. LLM = perception only.
LLMDirectSupervisor  -- HiSup-Direct: LLM sees state + messages and directly sets alpha and safety stock
                        per echelon (bounded, checked). Called every K weeks and on every new message.
"""
import json
import numpy as np
from scenario_text import expected_level, BASE_MU

def prepos_safety_stock(E, t, H, gain, base_ss):
    delta = E[t + H] - E[t]
    return max(0.0, base_ss + gain * delta * 4.0)

class FixedSupervisor:
    def __call__(self, obs, env, pol): pass

class OracleSupervisor:
    """Knows the announced events. mode='plan' puts them into the forecast/target (planned demand);
    mode='ss' only pre-positions safety stock (earlier, weaker rule). Events become known only from the
    week they are announced (no peeking)."""
    def __init__(self, events, T, H=4, gain=1.0, base_ss=0.0, mode="plan"):
        self.events, self.T, self.H, self.gain, self.base_ss, self.mode = events, T, H, gain, base_ss, mode
    def __call__(self, obs, env, pol):
        t = obs["t"]
        known = [e for e in self.events if e["released"] <= t]
        E = expected_level(known, self.T, key="pct")
        if self.mode == "plan":
            pol.set_plan(E / BASE_MU)
        else:
            pol.set_params(safety_stock=prepos_safety_stock(E, t, self.H, self.gain, self.base_ss))

class SharedPOSSupervisor:
    """Shares customer (POS) demand with every echelon; no text information (plan of ones)."""
    def __init__(self, T): self.M = np.ones(T + 12)
    def __call__(self, obs, env, pol): pol.set_plan(self.M)

class ReactiveSupervisor:
    def __init__(self, a_lo, a_hi, K=2, win=4):
        self.a_lo, self.a_hi, self.K, self.win = a_lo, a_hi, K, win
    def __call__(self, obs, env, pol):
        t = obs["t"]
        if t % self.K or t < self.win: return
        d = env.D[t - self.win:t]
        rising = d[-self.win // 2:].mean() > d[:self.win // 2].mean() * 1.05
        pol.set_params(alpha=self.a_hi if (rising or obs["backlog"].sum() > 0) else self.a_lo)

EXTRACT_SYSTEM = ("You are the demand-planning supervisor of a 4-echelon beer supply chain. "
  "You read short business messages and decide whether each one will change OUR customer demand. "
  "Ignore messages about other regions, other products, internal admin, or unconfirmed rumours. "
  "Answer only with JSON.")
EXTRACT_SCHEMA = {"type": "object", "properties": {
    "relevant": {"type": "boolean"},
    "start_week": {"type": "integer"},
    "duration_weeks": {"type": "integer"},
    "demand_change_pct": {"type": "number"}},
    "required": ["relevant", "start_week", "duration_weeks", "demand_change_pct"]}

EXTRACT_SYSTEM_V2 = ("You are the demand-planning supervisor of a beer supply chain. You read short business messages "
  "and extract any FUTURE CHANGE IN OUR CUSTOMER DEMAND. A message IS relevant when it describes something that "
  "affects how much of OUR product OUR customers will buy: promotions or displays of our product, holidays or "
  "seasons, local events in our region, closures of stores that sell our product, or competitor actions in our "
  "market. A message is NOT relevant when it is about internal admin, IT, maintenance, other countries, other "
  "brands abroad, or unconfirmed rumours. First write a short evidence sentence, then decide. Answer only with JSON.")
EXTRACT_SCHEMA_V2 = {"type": "object", "properties": {
    "evidence": {"type": "string"},
    "relevant": {"type": "boolean"},
    "start_week": {"type": "integer"},
    "duration_weeks": {"type": "integer"},
    "demand_change_pct": {"type": "number"}},
    "required": ["evidence", "relevant", "start_week", "duration_weeks", "demand_change_pct"]}

class LLMExtractSupervisor:
    def __init__(self, llm, feed, T, H, gain, base_ss, seed=0, prompt="v1"):
        self.system, self.schema = (EXTRACT_SYSTEM_V2, EXTRACT_SCHEMA_V2) if prompt == "v2" else (EXTRACT_SYSTEM, EXTRACT_SCHEMA)
        self.llm, self.feed, self.T = llm, feed, T
        self.H, self.gain, self.base_ss, self.seed = H, gain, base_ss, seed
        self.beliefs, self.trace = [], []
        self.E = expected_level([], T)
    def __call__(self, obs, env, pol):
        t = obs["t"]
        for m in [m for m in self.feed if m["week"] == t]:
            user = (f"Current week: {t}.\nMessage: \"{m['text']}\"\n"
                    "Return relevant (true/false), start_week (absolute week number), duration_weeks, and "
                    "demand_change_pct (e.g. 50 for +50%, -30 for -30%). If not relevant, use 0 for the numbers.")
            ans, raw = self.llm.chat_json(self.system, user, seed=self.seed * 1000 + t, schema=self.schema)
            ok = isinstance(ans, dict) and ans.get("relevant") is True
            if ok:
                ev = {"start": int(np.clip(ans["start_week"], t, self.T + 10)),
                      "duration": int(np.clip(ans["duration_weeks"], 1, 12)),
                      "pct": float(np.clip(ans["demand_change_pct"], -90, 200))}
                self.beliefs.append(ev)
                self.E = expected_level(self.beliefs, self.T, key="pct")
            self.trace.append({"week": t, "real": m["real"], "answer": ans, "raw": None if ans else raw})
        pol.set_plan(self.E / BASE_MU)

DIRECT_SYSTEM = ("You supervise the ordering policy of a 4-echelon beer supply chain "
  "(0=retailer, 1=wholesaler, 2=distributor, 3=factory). Each echelon orders with a proportional "
  "order-up-to rule: order = forecast + alpha*(target - inventory_position), target = forecast*4 + safety_stock. "
  "Small alpha smooths orders (less bullwhip) but reacts slowly; larger safety stock protects service but costs "
  "holding. Costs: holding 0.5 and backorder 1.0 per case-week; lead time 3 weeks. Goal: minimise total cost while "
  "keeping retailer fill rate >= 95%. Use business messages to anticipate demand changes; ignore irrelevant ones. "
  "Answer only with JSON.")
DIRECT_SCHEMA = {"type": "object", "properties": {
    "alpha": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
    "safety_stock": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
    "reason": {"type": "string"}}, "required": ["alpha", "safety_stock", "reason"]}

class LLMDirectSupervisor:
    def __init__(self, llm, feed, K=4, seed=0, alpha_bounds=(0.02, 1.0), ss_bounds=(0, 40)):
        self.llm, self.feed, self.K, self.seed = llm, feed, K, seed
        self.ab, self.sb = alpha_bounds, ss_bounds
        self.trace, self.seen = [], []
    def __call__(self, obs, env, pol):
        t = obs["t"]
        if t == 0: pol.set_plan(np.ones(80))          # same shared-POS information as the other supervisors
        new = [m for m in self.feed if m["week"] == t]
        self.seen += new
        if not new and t % self.K: return
        d = env.D[max(0, t - 8):t].tolist()
        msgs = "\n".join(f"- week {m['week']}: {m['text']}" for m in self.seen[-6:]) or "- none"
        user = (f"Week {t} of 52.\nRetailer demand last 8 weeks: {d}\n"
                f"Inventory on hand: {np.round(obs['inv'],1).tolist()}\nBacklog: {np.round(obs['backlog'],1).tolist()}\n"
                f"Inventory position: {np.round(obs['ip'],1).tolist()}\n"
                f"Current alpha: {np.round(pol.alpha,3).tolist()}  Current safety_stock: {np.round(pol.ss,1).tolist()}\n"
                f"Business messages received so far:\n{msgs}\n"
                f"Set alpha (each in [{self.ab[0]}, {self.ab[1]}]) and safety_stock (each in [{self.sb[0]}, {self.sb[1]}]) "
                "for the 4 echelons for the coming weeks, with a one-sentence reason.")
        ans, raw = self.llm.chat_json(DIRECT_SYSTEM, user, seed=self.seed * 1000 + t, schema=DIRECT_SCHEMA)
        valid = isinstance(ans, dict) and len(ans.get("alpha", [])) == 4 and len(ans.get("safety_stock", [])) == 4
        if valid:
            pol.set_params(alpha=np.clip(np.array(ans["alpha"], float), *self.ab),
                           safety_stock=np.clip(np.array(ans["safety_stock"], float), *self.sb))
        self.trace.append({"week": t, "valid": valid, "answer": ans})
