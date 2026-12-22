# Research design -- Gap G2 + G3
Working title: "Supervise, don't order: a hierarchical LLM supervisor that tames agent bullwhip
in multi-echelon supply chains"   (target: Q1 journal, e.g. IJPR / C&IE / EJOR-style OR journals)

## 1. Problem in one paragraph
Flat LLM agents that each place orders in a multi-echelon chain cut cost versus humans but are unstable:
orders vary from run to run ("agent bullwhip", Long et al. 2026). Classical smoothing (POUT, fixed alpha) or
RL with a fixed bullwhip-penalty weight trade bullwhip against service with ONE fixed setting
(deepbullwhip: POUT alpha=0.3 cuts cumulative BWR 96% but retailer fill rate collapses; Rozhkov et al. 2025:
higher bullwhip aversion lowers retailer service). Evidence from LLM+OR work (Duan et al. 2026, Baek et al. 2026)
says LLMs should set parameters and let solvers compute. No paper tests an LLM that supervises policy
parameters over time across echelons, measured on total cost, bullwhip and agent bullwhip.

## 2. Research questions
RQ1  Does a supervisory LLM tier (sets parameters) beat flat LLM agents (set orders) on total cost and on
     run-to-run variance (agent bullwhip / decision bullwhip)?
RQ2  Does state-dependent (adaptive) smoothing chosen by the supervisor beat the best FIXED smoothing
     (tuned OUT/POUT) on the cost-bullwhip-service frontier?
RQ3  When does the LLM add value over a non-LLM adaptive supervisor? Hypothesis: when the information that
     should change the policy is unstructured text (announced promotions, port closures, supplier news).
RQ4  How often must the supervisor be called (periodic vs event-triggered), and what does that cost in tokens/latency?

## 3. Framework (HiSup)
Tier 1 -- Supervisor LLM (one for the chain), called every K weeks or when a trigger fires
          (demand drift test, backlog spike, new text signal).
  Input : aggregate KPIs per echelon (demand mean/var over window, inventory, backlog, fill rate,
          recent BWR), parameter table history, optional text signals.
  Output: JSON {echelon: {"safety_stock": s_k, "alpha": a_k}} within hard bounds.
  Grounding (P18 lessons): persistent parameter table; schema + bound checker; optional tool
          evaluate(theta) = Monte Carlo what-if on a digital twin, so the LLM proposes and the simulator scores.
Tier 2 -- (later paper) coordinator for information sharing / contracts between echelons.
Tier 3 -- Executor per echelon: POUT
          O_k,t = max(0, F_k,t + a_k * (S_k,t - IP_k,t)),  S_k,t = F_k,t*(L_k+1) + s_k
          F = exponential smoothing of incoming orders; guardrails: order cap, max change per week.
          (Optional variant: small RL executor.)

## 4. Environment (frozen spec, comparable to Long et al. 2026)
4-echelon serial beer game: retailer, wholesaler, distributor, factory.
Holding 0.5, backorder 1.0 per case-week; order lead 1, shipping lead 2 (factory production 2).
Initial on-hand 12, pipelines filled with 4. Horizons 25 and 52 weeks.
Demand scenarios: S1 classic C(4,8) (step at week 5); S2 stationary N(8,2); S3 seasonal;
S4 shock (+50% for 6 weeks); S5 jump diffusion (Jannelli); S6 text-announced shocks (signal k weeks ahead).
Later: stochastic lead times; divergent network (gym-invmgmt) for the "global" extension.

## 5. Methods compared
B1 OUT (tuned)          B2 POUT fixed alpha (tuned)     B3 flat LLM per echelon (Long et al. prompt)
B4 flat LLM + budget guardrail (Long et al. best config)  B5 rule-based adaptive supervisor (no LLM)
B6 Bayesian-optimisation supervisor (no LLM)               B7 RL (RPPO/MAPPO) -- optional
Ours: HiSup with small open LLM (Qwen3-4B) and one larger open model; periodic vs triggered; with/without what-if tool.

## 6. Metrics
Total cost (mean, CVaR95); per-echelon BWR and cumulative BWR; NSAmp; retailer fill rate;
agent bullwhip Var_r(q_k,t) and decision bullwhip V_eps (Long et al. definitions); tokens, LLM calls, latency.
30 seeds per configuration; paired tests (Wilcoxon) with Holm correction.

## 7. Hypotheses
H1 HiSup total cost < flat LLM (B3, B4).            H2 HiSup agent bullwhip < flat LLM by a large margin.
H3 HiSup dominates best fixed POUT on cost-bullwhip-fill frontier in non-stationary scenarios (S3-S6).
H4 HiSup > non-LLM supervisors (B5, B6) mainly in S6 (text signals); about equal in S1-S2 (honest result).
H5 Triggered calls give >= 80% of the gain with far fewer LLM calls than per-period agents.

## 8. Risks and answers
- "A tuned POUT is enough": true for stationary demand -> claim is for non-stationary + text signals (S3-S6).
- "Why an LLM, not a controller?": B5/B6 ablations + S6 isolate the value of reading text.
- Compute: supervisor ~13 calls per 52-week run vs 208 for flat agents -> feasible on a free local model.
