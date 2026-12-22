"""Flat-agent diagnostic: print prompts and the agents' state/orders week by week for one seed.
  python diag_flat.py --model qwen3:4b --pv 2 --seed 100      (needs Ollama)
  python diag_flat.py --dry                                  (no LLM: echo agent, prompt check only)"""
import argparse, json, numpy as np
from env import BeerGame
from policies import run_policy
from supervisors_v3 import FlatLLMPolicy
import scenario_text
class Echo:
    def chat_json(self, system, user, seed=None, schema=None):
        q = int(user.split("Incoming order this week: ")[1].split(" ")[0]); return {"order_quantity": q}, json.dumps({"order_quantity": q})
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="qwen3:4b"); ap.add_argument("--pv", type=int, default=2)
ap.add_argument("--seed", type=int, default=100); ap.add_argument("--dry", action="store_true"); ap.add_argument("--weeks", type=int, default=16)
a = ap.parse_args()
d, feed, ev = scenario_text.generate(a.seed, 52)
if a.dry: llm = Echo()
else:
    from llm_client import OllamaClient; llm = OllamaClient(model=a.model, temperature=0.2, max_tokens=200 if a.pv >= 3 else 60)
env = BeerGame(d); pol = FlatLLMPolicy(llm, env, feed, seed=a.seed, pv=a.pv)
obs = env.reset(); done = False
while not done:
    if obs["t"] in (1, 8):
        print(f"===== PROMPT (Wholesaler, week {obs['t']}) =====\n" + pol._prompt(1, obs))
    q = pol.act(obs)
    if obs["t"] < a.weeks:
        print(f"t={obs['t']:2d} D={d[obs['t']]:4.0f} | inv={obs['inv'].astype(int).tolist()} bl={obs['backlog'].astype(int).tolist()} "
              f"ip={obs['ip'].astype(int).tolist()} in={obs['incoming'].astype(int).tolist()} -> order={q.astype(int).tolist()}", flush=True)
    obs, _, done = env.step(q)
L = env.log; cost = L["cost"].sum()
for (t, k, raw) in pol.trace:
    if t in (8, 12) : print("RAW", t, k, raw)
print(f"total cost {cost:.0f}; zero-order share {(L['order']==0).mean():.2f}; invalid {pol.invalid}")
