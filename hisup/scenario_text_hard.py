"""Scenario S6-hard: the same demand process as S6, but the messages are written the way people actually write.
  - relative timing ("in 3 weeks", "the week after next", "in about a month") or absolute ("from week 23")
  - vague sizes ("somewhere between 50 and 70 percent more", "nearly double", "about a third less")
  - durations as "for about a month" / "until the end of week 30"
  - follow-up messages: reschedules, size revisions and cancellations of earlier announcements
  - tricky decoys: historical facts, unconfirmed ideas, other countries, other product lines
Ground truth for scoring = the LATEST announced version of each event (cancelled events have no effect)."""
import numpy as np
BASE_MU, BASE_SD = 8.0, 1.5

POS_MAG = [("about 40% more", 40), ("half again as much as usual", 50),
           ("somewhere between 50 and 70 percent more", 60), ("roughly 70% more", 70), ("nearly double the usual volume", 90)]
NEG_MAG = [("about a third less", -33), ("roughly 30% lower", -30), ("down by around 40%", -40),
           ("close to half of normal sales lost", -45)]
REAL = [  # (name, sign, template)
    ("end-cap promotion", +1, "Hi team, just confirmed with the retailer: our beer gets an end-cap promotion {when}, running {dur}. They expect {mag}."),
    ("summer campaign", +1, "Heads-up from marketing: the summer campaign for our beer starts {when} and lasts {dur}; we usually see {mag}."),
    ("city festival", +1, "FYI, the city festival takes place {when}, {dur}. Local beverage sales typically come in at {mag}."),
    ("store renovation", -1, "Bad news: two of our key stores close for renovation {when}, {dur}. Expect retail demand {mag}."),
    ("competitor discount", -1, "Competitor X is running a deep discount in our region {when}, {dur}; we estimate our sales {mag}."),
]
DECOYS = [
    "Reminder: last year's summer promotion lifted our sales by about 60%. Great work everyone!",
    "Marketing is considering a promotion sometime next quarter; nothing has been decided yet.",
    "Our sister company in Malaysia expects a 40% sales jump next month.",
    "The soft-drink team will run a promotion on their lemonade line in {w} weeks; our beer is not included.",
    "IT notice: the ERP will be down for maintenance this Saturday night; orders are not affected.",
    "Rumour from a trade fair: a new competitor may enter the market in two years.",
]

def when_text(r, k, s):
    opts = [f"in {k} weeks", f"from week {s}"]
    if k == 2: opts.append("the week after next")
    if k == 4: opts.append("in about a month")
    return opts[r.integers(len(opts))]

def dur_text(r, d, s):
    opts = [f"for {d} weeks", f"until the end of week {s + d - 1}"]
    if d == 4: opts.append("for about a month")
    if d == 2: opts.append("for two weeks")
    return opts[r.integers(len(opts))]

def generate(seed, T=52):
    r = np.random.default_rng(20_000 + seed)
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
        if w is not None and u < 0.15:                         # cancellation
            ver.append({"week": w, "action": "cancel"})
            feed.append({"week": w, "real": True, "event": i, "text": f"Update on the {name}: it has been cancelled."})
        elif w is not None and u < 0.35:                       # reschedule later
            s2 = s + int(r.integers(1, 3)); ver.append({"week": w, "start": s2, "duration": d, "pct": pct, "action": "update"})
            feed.append({"week": w, "real": True, "event": i, "text": f"Update on the {name}: it now starts in week {s2} instead of week {s}, same length."})
            s = s2
        elif w is not None and u < 0.50:                       # size revision
            mag2, pct2 = (POS_MAG if sign > 0 else NEG_MAG)[r.integers(len(POS_MAG) if sign > 0 else len(NEG_MAG))]
            ver.append({"week": w, "start": s, "duration": d, "pct": pct2, "action": "update"})
            feed.append({"week": w, "real": True, "event": i, "text": f"Update on the {name}: the retailer now expects {mag2}."})
            pct = pct2
        final = ver[-1]
        if final["action"] != "cancel":
            realised = final["pct"] / 100 * (1 + r.uniform(-0.2, 0.2)); mult[s:s + d] *= (1 + realised)
        events.append({"id": i, "name": name, "versions": ver, "cancelled": final["action"] == "cancel",
                       "start": s, "duration": d, "pct": final.get("pct", 0), "released": a})
        last_end = s + d
    for _ in range(int(r.integers(3, 5))):
        w = int(r.integers(1, T - 3))
        feed.append({"week": w, "real": False, "event": None, "text": DECOYS[r.integers(len(DECOYS))].format(w=int(r.integers(2, 5)))})
    feed.sort(key=lambda m: m["week"])
    demand = np.maximum(0, np.round(BASE_MU * mult[:T] + r.normal(0, BASE_SD, T)))
    return demand, feed, events

def known_events(events, t):
    """What a perfect reader knows at week t: latest announced version of each event, cancellations applied."""
    out = []
    for e in events:
        vs = [v for v in e["versions"] if v["week"] <= t]
        if not vs or vs[-1]["action"] == "cancel": continue
        v = vs[-1]; out.append({"start": v["start"], "duration": v["duration"], "pct": v["pct"]})
    return out
