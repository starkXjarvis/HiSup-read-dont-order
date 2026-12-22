"""Scenario S6-para: held-out phrasings. Written after the rule-based reader (rule_reader.py) and all LLM prompts
were frozen. The random draws are exactly those of S6-hard (same option counts in every list), so each seed has
the SAME demand path, events, revisions, cancellations and decoy weeks as S6-hard; only the wording differs.
Neither the LLM prompt nor the rules were changed for this scenario."""
import numpy as np
from scenario_text_hard import known_events  # noqa: F401  (same ground-truth logic)
BASE_MU, BASE_SD = 8.0, 1.5

NUMW = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
POS_MAG = [("an uplift of roughly two-fifths", 40), ("about 1.5 times normal volumes", 50),
           ("a 55-65% bump", 60), ("sales running at around 170% of baseline", 70),
           ("volumes approaching twice the normal level", 90)]
NEG_MAG = [("volumes down by one third", -33), ("sales at roughly 70% of their normal level", -30),
           ("a 35-45% dip", -40), ("sales at around 55% of normal", -45)]
REAL = [  # same names/signs/order as S6-hard; new wording
    ("end-cap deal", +1, "Good news from the account manager: the retailer has signed off on end-cap space for our beer {when}, {dur}. Their forecast: {mag}."),
    ("summer push", +1, "Marketing has locked in the summer push for our brand {when}, {dur}; past pushes have meant {mag}."),
    ("festival", +1, "The council has confirmed the city festival {when}, {dur}. Drinks sales in town usually see {mag}."),
    ("outlet refit", -1, "Heads-up: two of our biggest outlets will shut for a refit {when}, {dur}. Plan for {mag}."),
    ("Competitor X price cut", -1, "Intel from the field: Competitor X will slash prices across our territory {when}, {dur}; we should brace for {mag}."),
]
DECOYS = [
    "Recap: the spring promotion two years ago boosted our volumes by roughly 55%. Thanks all!",
    "Brainstorm item: we could maybe run a promo in the autumn - purely an idea at this stage.",
    "Our partner brewery in Vietnam is forecasting a 45% jump in its sales next month.",
    "The cider team runs a price promotion on their apple range {w} weeks from now; beer is out of scope.",
    "Systems: the order portal will be offline for an upgrade on Sunday; ordering continues as usual.",
    "Word at the trade show: a new craft brewer might open locally a couple of years from now.",
]

def when_text(r, k, s):
    opts = [f"{NUMW.get(k, k)} weeks from now", f"beginning with calendar week {s}"]
    if k == 2: opts.append("in a fortnight")
    if k == 4: opts.append("roughly four weeks out")
    return opts[r.integers(len(opts))]

def dur_text(r, d, s):
    opts = [f"over a {NUMW.get(d, d)}-week window", f"through calendar week {s + d - 1}"]
    if d == 4: opts.append("for a month or so")
    if d == 2: opts.append("for a fortnight")
    return opts[r.integers(len(opts))]

def generate(seed, T=52):
    r = np.random.default_rng(20_000 + seed)            # same stream as S6-hard
    mult = np.ones(T + 12); events, feed = [], []
    starts = sorted(r.choice(np.arange(9, T - 9), size=int(r.integers(2, 4)), replace=False)); last_end = -1
    for i, s in enumerate(starts):
        s = int(max(s, last_end + 3))
        if s > T - 7: break
        name, sign, tmpl = REAL[r.integers(len(REAL))]
        mag_txt, pct = (POS_MAG if sign > 0 else NEG_MAG)[r.integers(len(POS_MAG) if sign > 0 else len(NEG_MAG))]
        d = int(r.integers(2, 7)); k = int(r.integers(2, 6)); a = max(1, s - k)
        ver = [{"week": a, "start": s, "duration": d, "pct": pct, "action": "new"}]
        feed.append({"week": a, "real": True, "event": i,
                     "text": tmpl.format(when=when_text(r, s - a, s), dur=dur_text(r, d, s), mag=mag_txt)})
        u = r.random(); w = int(r.integers(a + 1, s)) if s - a >= 2 else None
        if w is not None and u < 0.15:
            ver.append({"week": w, "action": "cancel"})
            feed.append({"week": w, "real": True, "event": i, "text": f"The {name} has been called off; please take it out of the plan."})
        elif w is not None and u < 0.35:
            s2 = s + int(r.integers(1, 3)); ver.append({"week": w, "start": s2, "duration": d, "pct": pct, "action": "update"})
            feed.append({"week": w, "real": True, "event": i, "text": f"Change of plan on the {name}: pushed back to calendar week {s2} (was week {s}), same duration."})
            s = s2
        elif w is not None and u < 0.50:
            mag2, pct2 = (POS_MAG if sign > 0 else NEG_MAG)[r.integers(len(POS_MAG) if sign > 0 else len(NEG_MAG))]
            ver.append({"week": w, "start": s, "duration": d, "pct": pct2, "action": "update"})
            feed.append({"week": w, "real": True, "event": i, "text": f"Revised numbers for the {name}: the latest forecast is {mag2}."})
            pct = pct2
        final = ver[-1]
        if final["action"] != "cancel":
            realised = final["pct"] / 100 * (1 + r.uniform(-0.2, 0.2)); mult[s:s + d] *= (1 + realised)
        events.append({"id": i, "name": name, "versions": ver, "cancelled": final["action"] == "cancel",
                       "start": s, "duration": d, "pct": final.get("pct", 0), "released": a})
        last_end = s + d
    for _ in range(int(r.integers(3, 5))):
        w = int(r.integers(1, T - 3))
        feed.append({"week": w, "real": False, "event": None, "text": DECOYS[r.integers(len(DECOYS))].format(w=NUMW[int(r.integers(2, 5))])})
    feed.sort(key=lambda m: m["week"])
    demand = np.maximum(0, np.round(BASE_MU * mult[:T] + r.normal(0, BASE_SD, T)))
    return demand, feed, events
