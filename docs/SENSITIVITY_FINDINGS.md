# Task 2.17 - Sensitivity analysis (2026-12-01, CPU only, no LLM)
Code: 03_Code/hisup/sensitivity.py. Raw: sensitivity_hard.json. S6-hard demand and events; each setting re-tuned on
seeds 0-9 (retailer fill >= 95%), tested on seeds 100-159 (60). Readers: none = shared POS, perfect = oracle,
sim 4b = simulated 4b-like extraction errors (assumed rates, see EXECUTOR_FINDINGS.md). "Reading gain" = cost change
vs shared POS with the SAME executor (Wilcoxon p in brackets).

| Setting | inst POS | inst oracle gain | inst sim-4b gain | ech POS (vs inst POS) | ech oracle gain | ech sim-4b gain |
|---|---|---|---|---|---|---|
| Base (b/h 2, ship lead 2, noise sd 1.5) | 1,007 | -7.7% (7e-4) | -4.2% (0.046) | 842 (-16%) | -11.8% (<1e-4) | -10.2% (<1e-4) |
| b/h = 1 | 881 | -10.3% (<1e-4) | -7.4% (7e-4) | 791 (-10%) | -13.7% (<1e-4) | -12.3% (<1e-4) |
| b/h = 4 | 1,260 | -4.2% (0.19) | +0.3% (0.91) | 944 (-25%) | -12.8% (<1e-4) | -10.4% (<1e-4) |
| b/h = 9 | 1,930 | -2.3% (0.57) | +2.6% (0.47) | 1,157 (-40%) | -8.5% (<1e-4) | -6.1% (1e-4) |
| Ship lead 1 | 882 | -15.0% (<1e-4) | -12.6% (<1e-4) | 860 (-3%) | -9.1% (<1e-4) | -7.4% (1e-4) |
| Ship lead 3 | 2,714 | -6.1% (<1e-4) | -4.4% (5e-4) | 1,287 (-53%) | -15.9% (<1e-4) | -14.6% (<1e-4) |
| Demand noise sd 3 | 1,261 | -12.7% (<1e-4) | -9.7% (<1e-4) | 1,013 (-20%) | -11.0% (<1e-4) | -9.9% (<1e-4) |

## Findings
1. Reading text pays off in EVERY setting with the echelon executor: oracle -8.5% to -15.9%, 4b-like errors -6.1% to
   -14.6%, all p <= 1e-4. With the installation executor the gain disappears when backorders are expensive
   (b/h 4 and 9: oracle not significant, 4b-like reader slightly WORSE than no reading).
2. The echelon executor is cheaper than the installation executor without text in every setting (-3% to -53%);
   the advantage grows with backorder cost and lead time (installation POUT breaks down at ship lead 3: 2,714 vs 1,287).
3. One exception: with ship lead 1 and text, installation + oracle (750) beats echelon + oracle (782); echelon then
   over-serves (fill 0.989 vs target 0.95). Short-lead chains need little coordination - report honestly.
4. Robustness of 4b-like errors: echelon keeps 72-92% of the oracle gain across settings; installation 0-84%.
5. Conclusions of the base case are not an artefact of the cost ratio, lead time or noise level -> strengthens the
   paper. Still CPU-only with simulated readers; real-LLM confirmation comes from the replay of saved LLM plans.
