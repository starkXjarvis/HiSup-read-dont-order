# Task 2.16 - Executor choice (2026-12-01, CPU only, no LLM)
Code: 03_Code/hisup/executors.py (EchelonPOUT), exec_compare.py. Raw: exec_compare_{hard,s6}.json + _perseed.jsonl.
Question: our oracle/plan-POUT is an installation-level heuristic, not the Clark-Scarf / Gallego-Ozer echelon policy.
Does a theory-backed echelon executor change the results?

## Executors
- inst (current): installation POUT per echelon, own inventory position, forecast = smoothed shared POS x plan M[t].
- ech (new): echelon POUT. Stage k controls its ECHELON inventory position (stock + pipeline of stages 0..k
  minus customer backlog; Clark-Scarf). Target = planned demand over the echelon lead time 3(k+1) + review week
  + ss*sqrt(k+1). alpha = 1 would be echelon base-stock; tuned alpha is 0.1-0.2 (smoothed).
  Events enter as MMFE-style forecast updates (multiplier plan), the same plan as before.
- Tuning: seeds 0-9, retailer fill >= 95%, grid (alpha, ss, theta). Readers with text use the oracle-tuned
  parameters (as the LLM methods do). Re-tuning on seeds 0-19 gives the same parameters.

## Results, 60 test seeds (100-159); "vs POS" = vs shared POS with the SAME executor
S6-hard:
| Executor | Reader | Cost | cvar2 | Fill | BWR fac | vs POS | wins/60 | p |
|---|---|---|---|---|---|---|---|---|
| inst | none (shared POS) | 1,007 | 1,681 | 0.964 | 0.53 | - | - | - |
| inst | perfect (oracle) | 929 | 1,376 | 0.962 | 0.77 | -7.7% | 41 | 7e-4 |
| inst | sim 4b errors | 965 | 1,575 | 0.961 | 0.89 | -4.2% | 37 | 0.046 |
| inst | sim 8b errors | 962 | 1,481 | 0.962 | 0.87 | -4.4% | 36 | 0.039 |
| inst | sim 1.7b errors | 1,251 | 2,205 | 0.960 | 2.04 | +24.2% | 12 | <1e-4 |
| **ech** | none (shared POS) | **842** | 1,218 | 0.957 | 1.11 | - | - | - |
| **ech** | perfect (oracle) | **743** | 999 | 0.971 | 0.22 | **-11.8%** | 53 | <1e-4 |
| ech | sim 4b errors | 756 | 1,068 | 0.970 | 0.27 | -10.2% | 47 | <1e-4 |
| ech | sim 8b errors | 758 | 1,096 | 0.969 | 0.27 | -9.9% | 47 | <1e-4 |
| ech | sim 1.7b errors | 876 | 1,441 | 0.961 | 0.76 | +4.1% | 26 | 0.27 |
S6 (templated text): inst POS 1,032 / oracle 963 (-6.7%); ech POS 838 / oracle 766 (-8.5%, 46/60, p=4e-4);
ech sim 4b -5.8% (p=0.008), sim 8b -6.3% (p=0.003); inst sim 4b -1.5% (p=0.50), sim 8b -3.8% (p=0.11).
Simulated readers (exec_compare.READERS): per real event size error N(0, sd) pct points (4b 15, 8b 10, 1.7b 25),
start +-1 week (p 0.15/0.10/0.25), new->update overwrite (p 0.10/0.20/0.20), acting on a decoy (p 0/0.03/0.60).
Rates chosen to mimic the round-3 diagnosis; they are ASSUMPTIONS, not measured LLM behaviour.

## Findings
1. The echelon executor is much cheaper: shared POS -16% (1,007 -> 842), oracle -20% (929 -> 743) on S6-hard.
   Oracle + echelon is -26% vs the current main baseline (inst shared POS).
2. Reading text is worth MORE with the echelon executor: oracle gain -11.8% vs -7.7% (S6-hard), -8.5% vs -6.7% (S6).
3. It is far more ROBUST to extraction errors: with 4b/8b-like errors it keeps ~85% of the oracle gain
   (-10.2/-9.9 of -11.8) vs ~55% for inst (-4.2/-4.4 of -7.7); significant on both seed sets.
4. Bullwhip: factory BWR 0.22 with perfect reading vs 0.77 for inst. 1.7b-like decoy errors still hurt (+4%, ns),
   much less than with inst (+24%).
5. Caveat: S6 shared-POS echelon misses the fill target on test (0.935; train ok). Raising ss to 4 gives fill 0.950 at
   cost 895 - still -13% vs inst. Final run: tune with a small fill margin (e.g. 0.955 on train) or 20 train seeds.
6. Information regime: the echelon IP needs visibility of downstream stock (centralised information, Chen et al. 2000;
   Clark-Scarf). Same regime for all readers, so reader comparisons stay fair; state it in the paper.

## Decision (proposed)
- Main executor = echelon POUT (Clark-Scarf echelon inventory position, MMFE-style planned demand). Theory link:
  echelon base-stock is optimal for serial systems (Clark & Scarf 1960); with ADI it is optimal on a MODIFIED echelon IP
  (Gallego & Ozer 2003); our events are forecast updates (MMFE), so we use the forecast-update analogue + POUT smoothing.
  We do not claim optimality.
- Installation POUT stays as an ablation ("decentralised executor") - shows the reading gain depends on the executor.
- LLM extraction does not depend on the executor -> in the final run, save each method's weekly plan once and replay
  it through both executors (no extra LLM calls).
- Must confirm with REAL LLM traces (final run); the simulated-reader rows are only indicative.
