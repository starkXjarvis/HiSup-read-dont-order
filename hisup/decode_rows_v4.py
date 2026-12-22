"""Rebuild .jsonl records from the row text copied out of the Kaggle v4 live log (Dec 2026).
  python decode_rows_v4.py <rows.txt> <out_hard.jsonl> <out_para.jsonl>
Row: scen|method|seed|llm_calls|abstained|v|trace|finalplan
  scen   h = S6-hard, p = S6-para;  method v<model>[_rK]  -> hisup_vote3_<model>_t0.7[_rK]
  trace  week:real:event:enc joined by ';'  enc = a,event_id,start,duration,pct  (a = n/u/c/i; 'u,-1,,,' = abstain)
  finalplan  id,start,duration,pct joined by '/'
The plan is rebuilt with LLMExtractVote's update rule and checked against finalplan for every row."""
import json, sys

ACT = {"n": "new", "u": "update", "c": "cancel", "i": "ignore"}

def dec_of(enc):
    if enc == "u,-1,,,": return None                                  # abstain (no majority)
    a, eid, s, d, p = enc.split(",")
    act = ACT[a]
    if act == "ignore": return {"action": "ignore"}
    if act == "cancel": return {"action": "cancel", "event_id": int(eid)}
    out = {"action": act, "start": int(s), "duration": int(d), "pct": float(p)}
    if act == "update": out["event_id"] = int(eid)
    return out

def decode(line):
    scen, m, seed, calls, abst, rt, tr, fp = line.split("|")
    assert rt == "v"
    model, _, rep = m[1:].partition("_")
    method = f"hisup_vote3_{model}_t0.7" + (f"_{rep}" if rep else "")
    plan, nid, trace = {}, 0, []
    for e in (tr.split(";") if tr else []):
        w, real, ev, enc = e.split(":", 3)
        dec = dec_of(enc)
        if dec is not None:
            if dec["action"] == "new": plan[nid] = {k: dec[k] for k in ("start", "duration", "pct")}; nid += 1
            elif dec["action"] == "update" and dec["event_id"] in plan: plan[dec["event_id"]] = {k: dec[k] for k in ("start", "duration", "pct")}
            elif dec["action"] == "cancel" and dec["event_id"] in plan: del plan[dec["event_id"]]
        trace.append({"week": int(w), "real": real == "1", "event": int(ev) if ev != "" else None, "decision": dec,
                      "plan_after": {int(i): dict(x) for i, x in plan.items()}})
    want = sorted(tuple(float(v) for v in x.split(",")) for x in fp.split("/")) if fp else []
    got = sorted((float(i), float(x["start"]), float(x["duration"]), float(x["pct"])) for i, x in plan.items())
    assert want == got, (line[:60], want, got)
    assert sum(1 for t in trace if t["decision"] is None) == int(abst)
    return ("hard" if scen == "h" else "para"), {"method": method, "seed": int(seed), "llm_calls": int(calls),
                                                 "abstained": int(abst), "trace": trace}

if __name__ == "__main__":
    outs = {"hard": open(sys.argv[2], "w"), "para": open(sys.argv[3], "w")}
    n = 0
    for line in open(sys.argv[1]).read().split("\n"):
        if not line.strip(): continue
        scen, r = decode(line); outs[scen].write(json.dumps(r) + "\n"); n += 1
    print(n, "records, all final plans verified")
