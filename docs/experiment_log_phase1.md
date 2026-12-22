# Pilot findings (2026-11-29) -- classical baselines, no LLM yet
Environment: 4-echelon beer game, holding 0.5 / backorder 1.0 (Long et al. 2026), order lead 1, shipping lead 2.
Tuning on seeds 0-9, evaluation on held-out seeds 100-129 (30 seeds). Code: 03_Code/hisup/.

## 1. Cost-only tuning (baselines_summary.csv)
- Tuned OUT (alpha=1) amplifies heavily: cumulative BWR at factory 47-320x.
- Cost-optimal POUT drives alpha to the lower grid edge (0.02-0.05): "order the forecast" is cheapest
  with these costs, but retailer fill rate drops (0.84 seasonal, 0.92 stationary).
- On the classic C(4,8) path (25 weeks), tuned POUT costs 412 vs OUT 1,848. NOTE: tuned and tested on the same
  single path (optimistic); Long et al.'s best LLM setup averaged 1,585 on THEIR fixed 25-week path
  (not necessarily the same path) -> must re-run on their exact path before comparing.
  Still a warning: LLM papers compare against humans; we must include tuned OR baselines.

## 2. Service-constrained tuning, fill >= 95% (pout_constrained_fill95.csv)
- Seasonal demand (S3, 52 wk): meeting 95% fill forces alpha=0.3 -> cost 7,982 vs 3,060 cost-only,
  cumulative BWR 36 vs 1. One fixed alpha cannot serve both calm and peak periods.

## 3. Reactive rule-based adaptive alpha (pilot_rule_adaptive_fill95.csv)
- Switching alpha on observed trend/backlog did NOT help (S3: 8,849 and fill 0.914; worse elsewhere).
  Reacting to what already happened adds bullwhip. -> A supervisor needs ANTICIPATION, not reaction.

## 4. Informed (anticipatory) supervisor (pilot_informed_fill95.csv) -- upper-bound test
- Supervisor knows the expected demand level H weeks ahead (seasonal calendar / announced event) and
  pre-positions stock by raising safety stock.
- S3 seasonal: cost 3,281 vs 7,982 for the best fixed POUT at the same service target (-59%),
  cumulative BWR 7.0 vs 35.8, fill 0.946 on test (0.95 on train).
- S4 short shock (+50% for 6 weeks): no gain (2,813 vs 2,818).

## Implication for the paper
The value of a supervisor comes from FORWARD-LOOKING information. In real chains that information
often arrives as text (promotion plans, holiday calendars, port/strike news, supplier notices).
=> Central claim to test: an LLM supervisor that reads such text and sets (alpha, safety stock)
   recovers much of the informed-supervisor gain, while flat LLM agents and reactive rules do not.
Next: build scenario S6 (text signals), the LLM supervisor (Qwen3-4B via Ollama), flat-LLM baseline.
