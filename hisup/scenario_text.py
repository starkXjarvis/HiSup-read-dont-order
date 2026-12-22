"""Scenario S6: demand changes that are ANNOUNCED IN TEXT before they happen.

Each episode (52 weeks, base demand ~ N(8, 1.5)) contains:
  - 2-3 real events (promotion, holiday peak, demand drop), each announced 2-4 weeks ahead in a short
    business message. The realised effect is noisy around the announced size (+-20% of the change).
  - 2-3 decoy messages that should NOT change ordering (other regions, internal IT, vague rumours).
The generator returns the demand path, the message feed, and the ground-truth events (for the oracle
and for scoring the LLM's extraction)."""
import numpy as np

BASE_MU, BASE_SD = 8.0, 1.5

REAL_TEMPLATES = [
    ("promo",   "Marketing: a national price promotion on our beer starts in week {s} and runs for {d} weeks. "
                "Last time a similar promotion lifted sales by about {p}%."),
    ("promo",   "Retail partner update: from week {s} our product will be on end-cap displays in all stores for {d} weeks; "
                "they expect roughly {p}% more units sold during that period."),
    ("holiday", "Planning note: the holiday season begins in week {s}. Expect demand about {p}% above normal for {d} weeks."),
    ("event",   "Sales: a large sports event is scheduled in our region from week {s} for {d} weeks; "
                "beverage demand usually rises around {p}%."),
    ("drop",    "Notice: a competitor launches an aggressive discount in our market from week {s} for {d} weeks. "
                "We expect our sales to fall by about {q}%."),
    ("drop",    "Operations: due to road works, two large stores will be closed from week {s} for {d} weeks; "
                "this should reduce our retail demand by roughly {q}%."),
]
DECOY_TEMPLATES = [
    "IT: the ERP system will have scheduled maintenance this weekend; no impact on orders is expected.",
    "HR: the annual staff party is planned for week {w}.",
    "Industry news: a promotion has been announced for a soft-drink brand in another country.",
    "Rumour from a sales rep: a competitor might change its packaging next year; nothing confirmed.",
    "Finance: the quarterly budget review meeting moves to week {w}.",
    "Logistics: the warehouse will repaint its loading bays; shipping times are unchanged.",
]

def generate(seed, T=52):
    r = np.random.default_rng(10_000 + seed)
    mult = np.ones(T + 12)
    events, feed = [], []
    n_real = r.integers(2, 4)
    starts = sorted(r.choice(np.arange(8, T - 8), size=n_real, replace=False))
    last_end = -1
    for s in starts:
        s = int(max(s, last_end + 2))
        if s > T - 6: break
        kind, tmpl = REAL_TEMPLATES[r.integers(len(REAL_TEMPLATES))]
        d = int(r.integers(3, 7))
        if kind == "drop":
            pct = -int(r.choice([30, 35, 40, 45]))
        else:
            pct = int(r.choice([40, 50, 60, 70, 80]))
        lead = int(r.integers(2, 5))
        week_released = max(1, s - lead)
        realised = pct / 100 * (1 + r.uniform(-0.2, 0.2))
        mult[s:s + d] *= (1 + realised)
        text = tmpl.format(s=s, d=d, p=abs(pct), q=abs(pct))
        events.append({"start": s, "duration": d, "pct": pct, "realised": round(realised, 3),
                       "kind": kind, "released": week_released})
        feed.append({"week": week_released, "text": text, "real": True})
        last_end = s + d
    for _ in range(int(r.integers(2, 4))):
        w = int(r.integers(1, T - 2))
        feed.append({"week": w, "text": DECOY_TEMPLATES[r.integers(len(DECOY_TEMPLATES))].format(w=w + 2),
                     "real": False})
    feed.sort(key=lambda m: m["week"])
    noise = r.normal(0, BASE_SD, T)
    demand = np.maximum(0, np.round(BASE_MU * mult[:T] + noise))
    return demand, feed, events

def expected_level(events, T, base=BASE_MU, key="pct"):
    """Expected demand path implied by a list of events (start, duration, pct)."""
    E = np.full(T + 12, base)
    for e in events:
        s, d = int(e["start"]), int(e["duration"])
        if s < 0 or d <= 0: continue
        E[s:s + d] *= (1 + e[key] / 100.0)
    return E
