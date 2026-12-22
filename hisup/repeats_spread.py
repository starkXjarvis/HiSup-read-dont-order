import sys, numpy as np, json
sys_path_fix=__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
sys.argv=['x']+sys.argv[1:]
from revision_tables import load, P, ref
from revision_cpu import sim
from final_analysis import boot_ci
runs=load(sys.argv[1:])
ms=["hisup_vote3_qwen3-4b_t0.7"]+[f"hisup_vote3_qwen3-4b_t0.7_r{i}" for i in range(1,5)]
S=list(range(100,130))
same=float("nan")  # see identical-plan check below (name keys differ between files)
print('identical plan sequences share',same)
out={}
for ex in ['inst','ech']:
  b,o=ref('hard',ex,S,'fixed'); bt,_=ref('hard',ex,S,'tuned')
  bc=np.array([x['cost'] for x in b]); btc=np.array([x['cost'] for x in bt]); oc=np.array([x['cost'] for x in o])
  vs=[];vt=[]
  for m in ms:
    c=np.array([sim('hard',s,ex,P[ex]['perfect'],runs[('hard',m)][s]['trace'])['cost'] for s in S])
    vs.append(100*(c.mean()/bc.mean()-1)); vt.append(100*(c.mean()/btc.mean()-1))
  print(ex,'fixed',np.round(vs,1),'tuned',np.round(vt,1),'oracle fixed',round(100*(oc.mean()/bc.mean()-1),1))
  out[ex]={'fixed':vs,'tuned':vt,'oracle_fixed':100*(oc.mean()/bc.mean()-1)}
json.dump({'identical_plan_share':same,'per_run':out},open('../results/revision/repeats_100_129.json','w'),indent=1)
