"""Second batch of rows copied from the Kaggle v4 log (LLM-ordering blocks and S6-para extras).
  python decode_rows_v4b.py <rows.txt> <outdir>
Row kinds:
  A|method|seed|cost|fill|bwr|maxq|llm_calls|invalid|overrides|length_stops   (flat agents / OR->LLM, per-path stats)
  B|method|seed|q;q;...  with q = retailer,wholesaler,distributor,factory orders of one week   (flat repeats r1, r2)
  p|v<model>|...  Vote3 rows on S6-para, as in decode_rows_v4.py
  p|x3<model>|seed|calls|0|x|week:real:event:a,event_id,start_week,duration_weeks,demand_change_pct;...|   (single read, raw answers)
Writes llm_order_v7.jsonl (A rows merged with B orders) and v7_para2.jsonl (HiSup records)."""
import json, sys, os
from decode_rows_v4 import decode as decode_vote
ACT = {"n": "new", "u": "update", "c": "cancel", "i": "ignore"}
def num(x):
    f = float(x); return int(f) if f == int(f) else f
def main(src, outdir):
    A, B, H = {}, {}, []
    for line in open(src).read().split("\n"):
        if not line: continue
        k = line.split("|")
        if k[0] == "A":
            A[(k[1], int(k[2]))] = {"method": k[1], "seed": int(k[2]), "total_cost": float(k[3]), "fill": float(k[4]), "bwr_factory": float(k[5]),
                                    "maxq": float(k[6]), "llm_calls": int(k[7]), "invalid": int(k[8]), "overrides": int(k[9]) if k[9] else None, "length_stops": int(k[10])}
        elif k[0] == "B":
            B[(k[1], int(k[2]))] = [[int(v) for v in w.split(",")] for w in k[3].split(";")]
        elif k[5] == "v":
            _, r = decode_vote(line); H.append(r)
        else:
            tr = []
            for e in (k[6].split(";") if k[6] else []):
                w, real, ev, enc = e.split(":", 3)
                if enc == "~": ans = None
                else:
                    a, eid, s, d, p = enc.split(",")
                    ans = {"action": ACT.get(a, a), "event_id": num(eid), "start_week": num(s), "duration_weeks": num(d), "demand_change_pct": num(p)}
                tr.append({"week": int(w), "real": real == "1", "event": int(ev) if ev else None, "answer": ans})
            model = k[1][2:]
            H.append({"method": f"hisup_extract3_{model}_t0.2", "seed": int(k[2]), "llm_calls": int(k[3]), "trace": tr})
    for key, q in B.items():
        assert key in A; A[key]["orders"] = q; assert max(max(w) for w in q) == A[key]["maxq"], key
    with open(os.path.join(outdir, "llm_order_v7.jsonl"), "w") as f:
        for r in A.values(): f.write(json.dumps(r) + "\n")
    with open(os.path.join(outdir, "v7_para2.jsonl"), "w") as f:
        for r in H: f.write(json.dumps(r) + "\n")
    print(len(A), "ordering records,", len(B), "with orders;", len(H), "HiSup para records")
if __name__ == "__main__": main(*sys.argv[1:])
