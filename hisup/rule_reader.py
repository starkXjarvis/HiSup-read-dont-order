"""Rule-based (non-LLM) reader: keyword relevance rules + regular expressions for timing, duration and size,
and rule-based update / cancel handling. Same output as the LLM readers (an event list with plan_after traces),
so it is replayed through the same executors.

Protocol: the rules were written from the S6-hard message generator's vocabulary and checked only on the
training paths (seeds 0-9); they were frozen before the held-out phrasings (scenario_text_para.py) were written.
They therefore represent a template-aware rule set, i.e. a strong rule baseline on in-distribution text."""
import re
import numpy as np
from scenario_text import expected_level, BASE_MU

NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
       "a": 1, "an": 1}
IGNORE = [r"\blast (year|season|month|quarter)\b", r"\blifted\b", r"\bgreat work\b",                    # history
          r"\bconsidering\b", r"\bnothing (has been )?decided\b", r"\bnot (yet )?confirmed\b", r"\brumou?r\b",
          r"\bmight\b", r"\bmay\b", r"\bpossibl", r"\bin (two|\d+) years\b",                              # unconfirmed
          r"\bsister company\b", r"\banother country\b", r"\bmalaysia\b", r"\boverseas\b", r"\babroad\b",   # other market
          r"\bsoft-drink\b", r"\blemonade\b", r"\bnot included\b",                                       # other product
          r"\bIT notice\b", r"\bERP\b", r"\bmaintenance\b", r"\bnot affected\b", r"\bHR\b"]               # admin
UP_W = r"(more|higher|up|increase|rise|jump|lift|above)"
DOWN_W = r"(less|lower|down|fall|drop|lost|below|decrease|reduce)"

def _n(s):
    s = s.lower()
    return int(s) if s.isdigit() else NUM.get(s)

def parse_start(text, t):
    x = text.lower()
    m = re.search(r"from week (\d+)", x) or re.search(r"starts? in week (\d+)", x) or re.search(r"in week (\d+)", x)
    if m: return int(m.group(1))
    if "week after next" in x: return t + 2
    if "next week" in x: return t + 1
    if re.search(r"in about a month", x): return t + 4
    m = re.search(r"in (\d+|one|two|three|four|five|six|seven|eight) weeks?", x)
    if m and _n(m.group(1)): return t + _n(m.group(1))
    return None

def parse_duration(text, start):
    x = text.lower()
    m = re.search(r"until the end of week (\d+)", x)
    if m and start is not None: return int(m.group(1)) - start + 1
    if "about a month" in x and "for about a month" in x: return 4
    m = re.search(r"for (\d+|one|two|three|four|five|six|seven|eight) weeks?", x)
    if m and _n(m.group(1)): return _n(m.group(1))
    return None

def parse_pct(text):
    x = text.lower()
    sign = -1 if re.search(DOWN_W, x) and not re.search(r"\b" + UP_W + r"\b", x) else +1
    if re.search(r"\b" + DOWN_W + r"\b", x) and re.search(r"\b" + UP_W + r"\b", x):
        sign = -1 if x.rfind("less") > 0 or "lower" in x or "down" in x or "lost" in x else +1
    m = re.search(r"between (\d+) and (\d+) ?(%|percent)", x)
    if m: return sign * (int(m.group(1)) + int(m.group(2))) / 2
    if "double" in x: return 90.0 if re.search(r"(nearly|almost|close to) double", x) else 100.0
    if "half again" in x: return 50.0
    if re.search(r"a third (less|lower)", x): return -33.0
    if re.search(r"a third (more|higher)", x): return 33.0
    if "half" in x: return sign * (45.0 if re.search(r"(nearly|almost|close to) half", x) else 50.0)
    m = re.search(r"(\d+) ?(%|percent)", x)
    if m: return sign * float(m.group(1))
    return None

def words(s): return set(re.findall(r"[a-z]+", s.lower())) - {"the", "a", "on", "of", "our", "in", "for", "update", "to", "is"}

class RuleReader:
    def __init__(self, feed, T):
        self.feed, self.T = feed, T
        self.plan, self.text, self.next_id, self.trace = {}, {}, 0, []
    def _match(self, name):
        best, score = None, 0
        for i in self.plan:
            s = len(words(name) & words(self.text[i]))
            if s > score: best, score = i, s
        return best
    def decide(self, text, t):
        x = text.lower()
        if any(re.search(p, text if p.startswith(r"\bIT") or "ERP" in p or "HR" in p else x) for p in IGNORE):
            return {"action": "ignore"}
        m = re.match(r"\s*update on the (.+?):", x)
        if m:                                                    # follow-up message about a known event
            eid = self._match(m.group(1))
            if eid is None: return {"action": "ignore"}
            if "cancel" in x: return {"action": "cancel", "event_id": eid}
            ev = dict(self.plan[eid])
            m2 = re.search(r"now starts in week (\d+)", x)
            if m2: ev["start"] = int(m2.group(1))
            p = parse_pct(x.split(":", 1)[1])
            if p is not None and "now expects" in x: ev["pct"] = p
            return {"action": "update", "event_id": eid, **ev}
        s = parse_start(text, t); p = parse_pct(text)
        if s is None or p is None: return {"action": "ignore"}
        d = parse_duration(text, s) or 4
        return {"action": "new", "start": int(np.clip(s, t, self.T + 10)), "duration": int(np.clip(d, 1, 12)),
                "pct": float(np.clip(p, -90, 200))}
    def __call__(self, obs, env, pol):
        t = obs["t"]
        for m in [m for m in self.feed if m["week"] == t]:
            dec = self.decide(m["text"], t)
            if dec["action"] == "new":
                self.plan[self.next_id] = {k: dec[k] for k in ("start", "duration", "pct")}
                self.text[self.next_id] = m["text"]; self.next_id += 1
            elif dec["action"] == "update":
                self.plan[dec["event_id"]] = {k: dec[k] for k in ("start", "duration", "pct")}
            elif dec["action"] == "cancel":
                self.plan.pop(dec["event_id"], None)
            self.trace.append({"week": t, "real": m["real"], "event": m.get("event"), "decision": dec,
                               "plan_after": {int(i): e for i, e in self.plan.items()}})
        if pol is not None: pol.set_plan(expected_level(list(self.plan.values()), self.T) / BASE_MU)

def read_all(feed, T):
    """Run the reader over a whole feed without a simulation (the reader never depends on orders)."""
    rr = RuleReader(feed, T)
    for t in range(T): rr({"t": t}, None, None)
    return rr.trace
