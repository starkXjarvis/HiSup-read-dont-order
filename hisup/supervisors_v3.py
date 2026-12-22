"""Supervisors for S6-hard and the flat-LLM-agents baseline.
OracleHard           -- perfect reader: latest announced version of each event, cancellations applied.
LLMExtractV3         -- HiSup-Extract for realistic messages: the LLM sees the current list of planned events
                        and returns new / update / cancel actions; a deterministic plan feeds the POUT executor.
FlatLLMPolicy        -- flat LLM agents (Long et al. 2026 style): one LLM per echelon chooses the ORDER QUANTITY
                        every week; same information as HiSup (shared customer demand + business messages).
"""
import json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scenario_text import expected_level, BASE_MU
from scenario_text_hard import known_events

class OracleHard:
    def __init__(self, events, T): self.events, self.T = events, T
    def __call__(self, obs, env, pol):
        pol.set_plan(expected_level(known_events(self.events, obs["t"]), self.T) / BASE_MU)

V3_SYSTEM = ("You are the demand-planning supervisor of a beer supply chain. You maintain a list of planned future "
  "events that will change OUR customer demand. For each new business message decide what to do with the list:\n"
  "- action 'new': a confirmed future event affecting how much of OUR beer OUR customers buy (promotions or campaigns of "
  "our beer, holidays/festivals in our region, closures of stores selling our beer, competitor actions in our market).\n"
  "- action 'update': the message changes the timing or size of an event already on the list (give its event_id and the "
  "full corrected values).\n- action 'cancel': the message cancels an event on the list (give its event_id).\n"
  "- action 'ignore': anything else (history/past results, unconfirmed ideas or rumours, other countries, other product "
  "lines, internal admin/IT).\nConvert relative timing to ABSOLUTE week numbers using the current week (e.g. in week 16, "
  "'in 3 weeks' = week 19; 'the week after next' = current week + 2; 'about a month' = 4 weeks; 'until the end of week X' "
  "means the last week is X). Convert vague sizes to one number (e.g. 'between 50 and 70 percent more' = 60, 'nearly "
  "double' = 90, 'about a third less' = -33). Write a short evidence sentence first. Answer only with JSON.")
V3_SCHEMA = {"type": "object", "properties": {
    "evidence": {"type": "string"},
    "action": {"type": "string", "enum": ["new", "update", "cancel", "ignore"]},
    "event_id": {"type": "integer"},
    "start_week": {"type": "integer"}, "duration_weeks": {"type": "integer"}, "demand_change_pct": {"type": "number"}},
    "required": ["evidence", "action", "event_id", "start_week", "duration_weeks", "demand_change_pct"]}

class LLMExtractV3:
    def __init__(self, llm, feed, T, seed=0):
        self.llm, self.feed, self.T, self.seed = llm, feed, T, seed
        self.plan, self.next_id, self.trace = {}, 0, []
    def _list(self):
        if not self.plan: return "(no planned events)"
        return "\n".join(f"event_id {i}: weeks {e['start']}-{e['start'] + e['duration'] - 1}, {e['pct']:+.0f}%"
                         for i, e in self.plan.items())
    def __call__(self, obs, env, pol):
        t = obs["t"]
        for m in [m for m in self.feed if m["week"] == t]:
            user = (f"Current week: {t}.\nPlanned events:\n{self._list()}\nNew message: \"{m['text']}\"\n"
                    "Return evidence, action, event_id (-1 for new or ignore), start_week, duration_weeks, demand_change_pct "
                    "(use 0 for numbers you do not need).")
            ans, raw = self.llm.chat_json(V3_SYSTEM, user, seed=self.seed * 1000 + t, schema=V3_SCHEMA)
            a = ans.get("action") if isinstance(ans, dict) else None
            try:
                if a in ("new", "update"):
                    ev = {"start": int(np.clip(ans["start_week"], t, self.T + 10)),
                          "duration": int(np.clip(ans["duration_weeks"], 1, 12)),
                          "pct": float(np.clip(ans["demand_change_pct"], -90, 200))}
                    if a == "update" and ans["event_id"] in self.plan: self.plan[ans["event_id"]] = ev
                    else: self.plan[self.next_id] = ev; self.next_id += 1
                elif a == "cancel" and ans["event_id"] in self.plan:
                    del self.plan[ans["event_id"]]
            except (KeyError, TypeError, ValueError):
                pass
            self.trace.append({"week": t, "real": m["real"], "event": m.get("event"), "answer": ans})
        pol.set_plan(expected_level(list(self.plan.values()), self.T) / BASE_MU)

ROLES = ["Retailer", "Wholesaler", "Distributor", "Factory"]
UP = ["Wholesaler", "Distributor", "Factory", "production"]
FLAT_SCHEMA = {"type": "object", "properties": {"order_quantity": {"type": "integer"}}, "required": ["order_quantity"]}
FLAT_SCHEMA_R = {"type": "object", "properties": {"reasoning": {"type": "string"}, "order_quantity": {"type": "integer"}},
                 "required": ["reasoning", "order_quantity"]}   # pv3: short reasoning before the order (InvAgent-style CoT)

class FlatLLMPolicy:
    """Drop-in replacement for POUT: act(obs) returns the 4 orders chosen by 4 LLM agents (in parallel)."""
    def __init__(self, llm, env, feed, seed=0, n=4, pv=1, cap=200, budget=None):
        self.llm, self.env, self.feed, self.seed, self.n, self.pv = llm, env, feed, seed, n, pv
        self.cap = float(cap)                               # hard order limit per week (same role as the OR executor's cap)
        self.budget = None if budget is None else float(budget) * float(np.sum(env.D))   # Long et al. guardrail: total orders <= budget x total demand
        self.spent = np.zeros(n)
        self.trace = []
        self.pool = ThreadPoolExecutor(max_workers=n); self.invalid = 0; self.invalid_kind = {"parse": 0, "schema": 0}
    def set_params(self, **k): pass
    def set_plan(self, M): pass
    def _prompt(self, k, obs):
        t = obs["t"]; msgs = [m for m in self.feed if m["week"] <= t][-6:]
        msg_txt = "\n".join(f"- week {m['week']}: {m['text']}" for m in msgs) or "- none"
        return (f"You are the {ROLES[k]} in the Beer Distribution Game (week {t} of 52).\n"
                f"Your objective is to minimize total supply chain costs. You receive orders from your downstream "
                f"customer and order from the {UP[k]}.\nCosts: holding 0.50 per case per week; backorder 1.00 per case per week.\n"
                "Order lead time: 1 week. Shipping lead time: 2 weeks.\n"
                f"Current inventory: {obs['inv'][k]:.0f} cases\nCurrent backlog: {obs['backlog'][k]:.0f} cases\n"
                + (f"On order / in transit to you, not yet received: {obs['ip'][k] - obs['inv'][k] + obs['backlog'][k]:.0f} cases\n"
                   f"Inventory position (inventory - backlog + on order): {obs['ip'][k]:.0f} cases\n" if self.pv >= 2 else "") +
                f"Incoming order this week: {obs['incoming'][k]:.0f} cases\nLast order you placed: {obs['last_order'][k]:.0f} cases\n"
                f"Shared information from the orchestrator - end-customer demand this week: {self.env.D[t]:.0f} cases; "
                f"last 5 weeks: {self.env.D[max(0, t - 5):t].astype(int).tolist()}\n"
                f"Business messages so far:\n{msg_txt}\n"
                + self._limits(k) + ("Decide how many cases to order this week. Reply as JSON {\"order_quantity\": <integer>}." if self.pv < 3 else
                   "First reason briefly (at most 2 sentences) about your inventory position, backlog and expected demand, "
                   "then decide how many cases to order this week. Reply as JSON {\"reasoning\": <string>, \"order_quantity\": <integer>}."))
    def _ask(self, k, obs):
        ans, raw = self.llm.chat_json("You are a supply chain ordering agent. Answer only with JSON.",
                                    self._prompt(k, obs), seed=self.seed * 10_000 + obs["t"] * 10 + k,
                                    schema=FLAT_SCHEMA_R if self.pv >= 3 else FLAT_SCHEMA)
        self.trace.append((obs["t"], k, raw))
        if isinstance(ans, dict) and isinstance(ans.get("order_quantity"), (int, float)):
            return self._clip(k, ans["order_quantity"])
        self.invalid += 1
        self.invalid_kind["parse" if ans is None else "schema"] += 1
        return self._clip(k, obs["incoming"][k])    # fallback: pass the order along
    def _limits(self, k):
        s = f"Maximum order per week: {self.cap:.0f} cases.\n" if self.cap < 200 else ""
        if self.budget is not None: s += f"Remaining order budget for the rest of the game: {max(0.0, self.budget - self.spent[k]):.0f} cases.\n"
        return s
    def _clip(self, k, q):
        q = float(np.clip(q, 0, self.cap))
        if self.budget is not None: q = min(q, max(0.0, self.budget - self.spent[k]))
        return q
    def act(self, obs):
        q = np.array(list(self.pool.map(lambda k: self._ask(k, obs), range(self.n))))
        self.spent += q
        return q
