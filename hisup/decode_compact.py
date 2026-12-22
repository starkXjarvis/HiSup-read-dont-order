"""Rebuild results .jsonl records (with plan_after traces) from the COMPACT lines printed to the Kaggle log by
run_all_v7.py.   python decode_compact.py <log_text_file> <out_hard.jsonl> <out_para.jsonl>
Voted readers: the plan is rebuilt with the same update rule as LLMExtractVote; single reads with rebuild_v3."""
import json, sys
from final_analysis import rebuild_v3

ACT = {"n": "new", "u": "update", "c": "cancel", "i": "ignore"}

def rebuild_vote(tr):
    plan, nid, out = {}, 0, []
    for week, real, event, d in tr:
        dec = None if d is None else {"action": ACT.get(d[0], d[0]), "event_id": d[1], "start": d[2], "duration": d[3], "pct": d[4]}
        if dec is not None:
            if dec["action"] == "new": plan[nid] = {"start": dec["start"], "duration": dec["duration"], "pct": dec["pct"]}; nid += 1
            elif dec["action"] == "update" and dec["event_id"] in plan: plan[dec["event_id"]] = {"start": dec["start"], "duration": dec["duration"], "pct": dec["pct"]}
            elif dec["action"] == "cancel" and dec["event_id"] in plan: del plan[dec["event_id"]]
        out.append({"week": week, "real": bool(real), "event": event, "decision": dec, "plan_after": {int(i): dict(e) for i, e in plan.items()}})
    return out

def decode(line):
    c = json.loads(line.split("COMPACT ", 1)[1])
    r = {"method": c["method"], "seed": c["seed"], "total_cost": c["cost"], "fill": c["fill"], "bwr_cum": [c["bwr"]] * 4, "max_order": c["maxq"]}
    for k in ["llm_calls", "invalid", "overrides", "abstained", "length_stops", "filtered"]:
        if k in c: r[k] = c[k]
    if "orders" in c: r["orders"] = c["orders"]
    if "tr" in c:
        if c["rt"] == "v": r["trace"] = rebuild_vote(c["tr"])
        else:
            tr = [{"week": w, "real": bool(re), "event": ev,
                   "answer": None if d is None else {"action": ACT.get(d[0], d[0]), "event_id": d[1], "start_week": d[2], "duration_weeks": d[3], "demand_change_pct": d[4]}}
                  for w, re, ev, d in c["tr"]]
            r["trace"] = rebuild_v3(tr)
    return c["scen"], r

if __name__ == "__main__":
    text = open(sys.argv[1], encoding="utf-8").read()
    seen, outs = set(), {"hard": open(sys.argv[2], "w"), "para": open(sys.argv[3], "w")}
    for line in text.splitlines():
        if "COMPACT {" not in line: continue
        scen, r = decode(line[line.index("COMPACT {"):])
        key = (scen, r["method"], r["seed"])
        if key in seen: continue
        seen.add(key); outs[scen].write(json.dumps(r) + "\n")
    print(len(seen), "records")
