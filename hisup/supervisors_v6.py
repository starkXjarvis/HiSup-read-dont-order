"""Task 2.15 (2026-12-01): decoy / relevance filter before extraction.
Small models (qwen3:1.7b) act on decoys consistently, so self-consistency voting cannot catch it (round 3).
Here every message first goes through a narrow CHECKLIST classifier; the code (not the model) combines the answers:
    relevant = refers_to_planned_event  OR  (future AND confirmed AND our_product AND our_market)
Only relevant messages reach the (voted) extractor. Filter answers are voted too (majority of k)."""
from collections import Counter
from scenario_text import expected_level, BASE_MU
from supervisors_v4 import LLMExtractVote

FILTER_SYSTEM = ("You screen business messages for the demand planner of OUR beer brand in OUR home region. "
  "Answer each checklist question about the message with true or false. Be strict: only what the message itself says counts.\n"
  "- refers_to_planned_event: the message is an update or cancellation of one of the events on the planned list.\n"
  "- future: it is about something that WILL happen (not past results or history).\n"
  "- confirmed: it is decided/confirmed (not an idea under consideration, a rumour, or 'may').\n"
  "- our_product: it concerns OUR beer (not another product line such as soft drinks, not IT or admin).\n"
  "- our_market: it concerns OUR region/customers (not another country or a sister company).\n"
  "Write one short evidence sentence first. Answer only with JSON.")
FILTER_SCHEMA = {"type": "object", "properties": {
    "evidence": {"type": "string"}, "refers_to_planned_event": {"type": "boolean"}, "future": {"type": "boolean"},
    "confirmed": {"type": "boolean"}, "our_product": {"type": "boolean"}, "our_market": {"type": "boolean"}},
    "required": ["evidence", "refers_to_planned_event", "future", "confirmed", "our_product", "our_market"]}

def relevant_from(a, plan_nonempty):
    if not isinstance(a, dict): return None
    try:
        if a["refers_to_planned_event"] is True and plan_nonempty: return True
        return all(a[k] is True for k in ("future", "confirmed", "our_product", "our_market"))
    except KeyError:
        return None

class LLMFilterVote(LLMExtractVote):
    def __init__(self, llm, feed, T, seed=0, k=3, kf=3, **kw):
        super().__init__(llm, feed, T, seed=seed, k=k, **kw)
        self.kf, self.filtered = kf, 0
    def __call__(self, obs, env, pol):
        t = obs["t"]
        for m in [m for m in self.feed if m["week"] == t]:
            fu = f"Current week: {t}.\nPlanned events:\n{self._list()}\nMessage: \"{m['text']}\""
            fa = [self.llm.chat_json(FILTER_SYSTEM, fu, seed=self.seed * 1000 + t * 10 + 5 + j, schema=FILTER_SCHEMA)[0] for j in range(self.kf)]
            fv = [relevant_from(a, bool(self.plan)) for a in fa]
            rel, n = Counter(fv).most_common(1)[0]
            if rel is not True or n <= self.kf // 2:            # not relevant, or no majority -> skip message
                self.filtered += 1
                self.trace.append({"week": t, "real": m["real"], "event": m.get("event"), "decision": "filtered",
                                   "filter_votes": fv, "plan_after": {int(i): e for i, e in self.plan.items()}})
                continue
            # relevant -> voted extraction (same as LLMExtractVote, one message)
            sub = LLMExtractVote.__new__(LLMExtractVote); sub.__dict__ = self.__dict__
            feed_backup = self.feed; self.feed = [m]
            try:
                LLMExtractVote.__call__(sub, obs, env, pol)
            finally:
                self.feed = feed_backup
            self.trace[-1]["filter_votes"] = fv
        pol.set_plan(expected_level(list(self.plan.values()), self.T) / BASE_MU)
