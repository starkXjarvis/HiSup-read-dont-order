"""Round-3 methods (2026-12-01).
LLMExtractVote -- HiSup-Extract with an ABSTAIN rule (self-consistency): each message is read k times with different
                  sampling seeds; the plan changes only if a majority agrees on the action (and, for new/update, on the
                  numbers within tolerance). Otherwise the message is ignored -> the executor keeps the shared-POS plan.
                  Cf. ReasonCast's 'skip' route (exact fallback to the no-text forecast).
ORLLMPolicy    -- OR->LLM (Baek et al. 2026): the OR policy (POUT on shared POS) computes a recommended order for every
                  echelon; one LLM per echelon sees the recommendation, its assumptions and the business messages and
                  returns the final order (it may override)."""
import numpy as np
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from scenario_text import expected_level, BASE_MU
from supervisors_v3 import V3_SYSTEM, V3_SCHEMA, ROLES, UP

# v5 = v3 + event names: the planned-event list shows a short name for each event, and the rules say explicitly when a
# message is an UPDATE (it refers back to an event already on the list) versus a NEW event (a different occasion, even
# if its timing overlaps). Fix for the main 8b error in round 3: NEW announcements treated as updates.
V5_SYSTEM = V3_SYSTEM.replace("- action 'update': the message changes the timing or size of an event already on the list (give its event_id and the "
  "full corrected values).", "- action 'update': the message explicitly refers back to an event ALREADY on the list (same occasion, e.g. 'Update on the "
  "summer campaign') and changes its timing or size (give its event_id and the full corrected values). A message that announces "
  "a DIFFERENT occasion is 'new', even if its weeks overlap an event on the list or the list is not empty.")
assert V5_SYSTEM != V3_SYSTEM
V5_SCHEMA = {"type": "object", "properties": dict(V3_SCHEMA["properties"], event_name={"type": "string"}),
             "required": V3_SCHEMA["required"] + ["event_name"]}

class LLMExtractVote:
    def __init__(self, llm, feed, T, seed=0, k=3, tol_week=1, tol_pct=15, names=False):
        self.llm, self.feed, self.T, self.seed, self.k = llm, feed, T, seed, k
        self.names = names
        self.sysmsg, self.schema = (V5_SYSTEM, V5_SCHEMA) if names else (V3_SYSTEM, V3_SCHEMA)
        self.tol_week, self.tol_pct = tol_week, tol_pct
        self.plan, self.next_id, self.trace, self.abstained = {}, 0, [], 0
    def _list(self):
        if not self.plan: return "(no planned events)"
        return "\n".join(f"event_id {i}: " + (f"{e.get('name', '?')}, " if self.names else "") +
                         f"weeks {e['start']}-{e['start'] + e['duration'] - 1}, {e['pct']:+.0f}%" for i, e in self.plan.items())
    def _decide(self, answers, t):
        acts = [a.get("action") if isinstance(a, dict) else None for a in answers]
        act, n = Counter(acts).most_common(1)[0]
        if act is None or n <= self.k // 2: return None                    # no majority -> abstain
        grp = [a for a in answers if isinstance(a, dict) and a.get("action") == act]
        try:
            if act in ("update", "cancel"):
                ids = Counter(int(a["event_id"]) for a in grp).most_common(1)[0]
                if ids[1] <= self.k // 2: return None
                eid = ids[0]
                if act == "cancel": return {"action": act, "event_id": eid}
                grp = [a for a in grp if int(a["event_id"]) == eid]
            if act in ("new", "update"):
                s = [int(np.clip(a["start_week"], t, self.T + 10)) for a in grp]
                d = [int(np.clip(a["duration_weeks"], 1, 12)) for a in grp]
                p = [float(np.clip(a["demand_change_pct"], -90, 200)) for a in grp]
                if max(s) - min(s) > 2 * self.tol_week or max(p) - min(p) > 2 * self.tol_pct: return None
                out = {"action": act, "start": int(np.median(s)), "duration": int(np.median(d)), "pct": float(np.median(p)),
                       "name": str(grp[0].get("event_name", ""))[:40]}
                if act == "update": out["event_id"] = eid
                return out
            return {"action": act}
        except (KeyError, TypeError, ValueError):
            return None
    def __call__(self, obs, env, pol):
        t = obs["t"]
        for m in [m for m in self.feed if m["week"] == t]:
            user = (f"Current week: {t}.\nPlanned events:\n{self._list()}\nNew message: \"{m['text']}\"\n"
                    "Return evidence, action, event_id (-1 for new or ignore), start_week, duration_weeks, demand_change_pct "
                    + ("and event_name (a short name of the occasion, e.g. 'summer campaign') " if self.names else "") +
                    "(use 0 for numbers you do not need).")
            answers = [self.llm.chat_json(self.sysmsg, user, seed=self.seed * 1000 + t * 10 + j, schema=self.schema)[0] for j in range(self.k)]
            dec = self._decide(answers, t)
            if dec is None: self.abstained += 1
            elif dec["action"] == "new":
                self.plan[self.next_id] = {k: dec[k] for k in ("start", "duration", "pct", "name")}; self.next_id += 1
            elif dec["action"] == "update" and dec["event_id"] in self.plan:
                self.plan[dec["event_id"]] = {**{k: dec[k] for k in ("start", "duration", "pct")}, "name": self.plan[dec["event_id"]].get("name", dec["name"])}
            elif dec["action"] == "cancel" and dec["event_id"] in self.plan:
                del self.plan[dec["event_id"]]
            self.trace.append({"week": t, "real": m["real"], "event": m.get("event"), "decision": dec,
                               "votes": [a.get("action") if isinstance(a, dict) else None for a in answers],
                               "plan_after": {int(i): e for i, e in self.plan.items()}})
        pol.set_plan(expected_level(list(self.plan.values()), self.T) / BASE_MU)

OR_SCHEMA = {"type": "object", "properties": {"reasoning": {"type": "string"}, "order_quantity": {"type": "integer"}},
             "required": ["reasoning", "order_quantity"]}

class ORLLMPolicy:
    """OR->LLM. inner = POUT with shared POS (tuned params); its order is the recommendation."""
    def __init__(self, llm, env, feed, inner, seed=0, n=4, cap=200):
        self.llm, self.env, self.feed, self.inner, self.seed, self.n = llm, env, feed, inner, seed, n
        self.cap = float(cap)
        self.pool = ThreadPoolExecutor(max_workers=n); self.invalid, self.overrides, self.trace = 0, 0, []
        self.M = np.ones(80)
    def set_params(self, **k): pass
    def set_plan(self, M): pass
    def _prompt(self, k, obs, rec):
        t = obs["t"]; msgs = [m for m in self.feed if m["week"] <= t][-6:]
        msg_txt = "\n".join(f"- week {m['week']}: {m['text']}" for m in msgs) or "- none"
        return (f"You are the {ROLES[k]} in the Beer Distribution Game (week {t} of 52). Objective: minimize total supply chain cost. "
                f"You order from the {UP[k]}.\nCosts: holding 0.50 per case per week; backorder 1.00 per case per week. "
                "Order lead time 1 week, shipping lead time 2 weeks.\n"
                f"Current inventory: {obs['inv'][k]:.0f}; backlog: {obs['backlog'][k]:.0f}; on order / in transit: "
                f"{obs['ip'][k] - obs['inv'][k] + obs['backlog'][k]:.0f}; inventory position: {obs['ip'][k]:.0f}; "
                f"incoming order this week: {obs['incoming'][k]:.0f}.\n"
                f"End-customer demand this week: {self.env.D[t]:.0f}; last 5 weeks: {self.env.D[max(0, t - 5):t].astype(int).tolist()}\n"
                f"Business messages so far:\n{msg_txt}\n"
                f"RECOMMENDATION from the operations-research policy: order {rec:.0f} cases. This policy is a tuned order-up-to "
                "rule on smoothed end-customer demand and your inventory position. Its assumptions: demand stays near its recent "
                "level; it does NOT read the business messages, so it cannot anticipate announced promotions, closures or cancellations.\n"
                + (f"Maximum order per week: {self.cap:.0f} cases.\n" if self.cap < 200 else "") +
                "Follow the recommendation unless the messages give a clear reason to change it. First reason briefly (at most 2 sentences), "
                "then reply as JSON {\"reasoning\": <string>, \"order_quantity\": <integer>}.")
    def _ask(self, k, obs, rec):
        ans, raw = self.llm.chat_json("You are a supply chain ordering agent. Answer only with JSON.", self._prompt(k, obs, rec),
                                      seed=self.seed * 10_000 + obs["t"] * 10 + k, schema=OR_SCHEMA)
        if isinstance(ans, dict) and isinstance(ans.get("order_quantity"), (int, float)):
            q = float(np.clip(ans["order_quantity"], 0, self.cap))
            if abs(q - rec) > 0.5: self.overrides += 1
            return q
        self.invalid += 1
        return float(rec)                                # fallback = the OR recommendation
    def act(self, obs):
        self.inner.set_plan(self.M)                       # shared POS (plan of ones)
        rec = self.inner.act(obs)
        q = np.array(list(self.pool.map(lambda k: self._ask(k, obs, rec[k]), range(self.n))))
        self.trace.append((obs["t"], rec.round(1).tolist(), q.tolist()))
        return q
