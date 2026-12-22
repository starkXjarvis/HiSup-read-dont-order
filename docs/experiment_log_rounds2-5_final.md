# Round 2 findings (2026-11-30, complete)
Raw analysis output: Google Drive MyDrive/SupplyChain_Colab/results/04_Experiments/round2_analysis_final.txt
Code: 03_Code/hisup/{scenario_text_hard.py, supervisors_v3.py, run_exp.py, analyze_round2.py}

## (a) Agent bullwhip on S6 -- HiSup-Extract v2 (qwen3:4b, T=0.2), 5 repeats x 30 demand paths
- Var_r(q_k,t) = 0.0 for every echelon; 0% of (seed, week, echelon) cells vary across repeats.
- Run-to-run CV of total cost = 0.00% (Long et al. 2026 report 26-52% for flat LLM agents).
- Reason: the LLM only produces a small structured event list (5 calls/run, low temperature, JSON schema),
  and the OR policy turns it into orders deterministically -> LLM randomness never reaches the orders.
- Caveat: at T=0.2 the extraction itself was deterministic here; a higher-temperature or harder-text run
  could produce occasional extraction differences. Flat-agent repeats still needed for a like-for-like comparison.

## (b) S6-hard (realistic messages: relative timing, vague sizes, reschedules, cancellations, tricky decoys)
| Method | n | Cost | CVaR95 | Fill | LLM calls/run | sec/run | vs shared POS | wins | p |
|---|---|---|---|---|---|---|---|---|---|
| Fixed POUT (no sharing) | 30 | 2,831 | 4,105 | 0.959 | 0 | - | +179.6% | 0/30 | <0.001 |
| Shared POS (baseline) | 30 | 1,027 | 1,681 | 0.962 | 0 | - | - | - | - |
| HiSup-Extract3 qwen3:1.7b | 30 | 1,065 | 1,816 | 0.956 | 7.3 | 8.3 | +5.2% | 17/30 | 0.91 |
| HiSup-Extract3 qwen3:4b | 30 | 1,013 | 1,632 | 0.963 | 7.3 | 10.4 | -0.2% | 20/30 | 0.39 |
| HiSup-Extract3 qwen3:8b | 30 | 992 | 1,575 | 0.961 | 7.3 | 19.8 | -2.0% | 19/30 | 0.28 |
| Oracle (perfect reader) | 30 | 927 | 1,340 | 0.961 | 0 | - | -8.4% | 22/30 | 0.010 |

## (c) Message handling accuracy on S6-hard
| Model | Decoys ignored | New event detected | New event exact (start, duration, size +-10) | Update detected | Update exact | Cancel detected |
|---|---|---|---|---|---|---|
| qwen3:1.7b | 0.35 | 0.80 | 0.50 | 1.00 | 0.36 | 0.20 |
| qwen3:4b | 1.00 | 0.89 | 0.76 | 0.96 | 0.67 | 1.00 |
| qwen3:8b | 0.98 | 0.84 | 0.89 | 1.00 | 0.82 | 1.00 |

## (d) Flat LLM agents (Long et al.-style, 4 parallel agents, qwen3:4b, T=0.2) on S6
| Method | n | Cost | CVaR95 | Fill | BWR factory | LLM calls/run | sec/run | vs shared POS | wins | p |
|---|---|---|---|---|---|---|---|---|---|---|
| Fixed POUT | 30 | 2,835 | 3,966 | 0.957 | 3.31 | 0 | - | +175% | 0/30 | <0.001 |
| Shared POS | 30 | 1,077 | 1,639 | 0.946 | 0.61 | 0 | - | - | - | - |
| Oracle | 30 | 994 | 1,386 | 0.952 | 0.87 | 0 | - | -5.0% | 21/30 | 0.020 |
| HiSup-Direct qwen3:4b | 30 | 1,272 | 2,778 | 0.945 | 0.89 | 16.6 | 40.9 | +16.5% | 4/30 | 0.006 |
| HiSup-Extract v2 qwen3:4b (round 1) | 30 | 994 | 1,386 | 0.952 | - | ~5 | - | -5% | 21/30 | 0.02 |
| **Flat LLM agents qwen3:4b** | 30 | **9,765** | **12,903** | **0.171** | 1.06 | 208 | 64.8 | **+848%** | 0/30 | <0.001 |
- Invalid replies: 0 per run (every reply was valid JSON) -> the failure is the model's decisions, not parsing.
- Failure mode is NOT classic bullwhip (factory BWR ~1.06) but ORDER STARVATION: 89% of all orders are 0;
  96% from week 26 on; in 74% of weeks all four agents order 0. Fill rate collapses to 17%, backorder cost dominates.
- CAUTION before using this in the paper: the flat prompt shows inventory, backlog, incoming order, last order,
  shared POS demand and messages, but NOT the pipeline/on-order quantity. Before claiming "flat agents are 10x worse",
  (1) print one week's prompt+reply to rule out a state bug, (2) add the pipeline line as Long et al. do,
  (3) try qwen3:8b. Otherwise a reviewer can call the baseline a strawman.

## Interpretation (final)
1. Agent bullwhip is eliminated by design when the LLM only perceives and the OR policy orders (strong result for G2).
2. With realistic text, value scales with reading ability: 1.7b HURTS (+5.2%), 4b breaks even (-0.2%), 8b helps
   (-2.0%, p=0.28 -> not significant over 30 seeds; recovers ~35% of the oracle's -8.4% gain). The interim -5.4%
   on 21 seeds was optimistic. 8b reads well (exactness 0.89 / 0.82) yet the cost gain is small -> remaining gap
   is partly in how extracted events map to the plan (look at the seeds where 8b loses).
3. Small models must not be trusted blindly -> confidence/abstain rule is the next safeguard to test.
4. Flat 4B agents fail badly (order starvation) - promising contrast, but the baseline needs the checks above first.

## Suggested next steps (need Nafiun's go-ahead; no new runs started)
- Flat-baseline sanity check (prompt dump + pipeline line + 8b) - small, cheap.
- Abstain/confidence rule for 1.7b/4b on S6-hard.
- Per-seed diagnosis of where 8b loses vs oracle.
- Flat-agent repeats for the agent-bullwhip comparison (after the baseline is fixed).

## (e) Flat-baseline sanity check (2026-11-30, 08:50-09:00 UTC)
Code: 03_Code/hisup/diag_flat.py (new), FlatLLMPolicy gets pv=2 option (adds "on order / in transit" and
"inventory position" lines), run_exp.py --pv. Outputs on Drive: SupplyChain_Colab/results/04_Experiments/flat_check/.
1. Prompt dump (dry run, echo agent): the state shown to each agent is correct (inventory, backlog, incoming
   order, shared POS, messages). No state bug -> the original result is the model's own behaviour.
2. qwen3:4b, original prompt, seed 100: cost 9,385, 88% zero orders. The RETAILER orders 0 every week while
   its backlog climbs to 99 cases (inventory position -99). Upstream echelons order occasionally.
3. qwen3:4b, + pipeline/inventory-position lines (pv2), seed 100: cost 11,211, 99% zero orders, retailer
   backlog 132. Giving the missing information made it WORSE -> missing pipeline info is not the cause.
4. qwen3:8b (pv2): not run - the Colab runtime stopped responding at ~08:53 UTC and would not reconnect.
Interpretation: with thinking off and a bare JSON integer reply (num_predict 60), qwen3:4b cannot do the
ordering task at all. Long et al. report Qwen-3 4B as their best model, most likely WITH reasoning.
For a fair flat baseline (reviewer-proof) still to do:
  (a) let the agent reason first: schema {"reasoning": <=2 sentences, "order_quantity": int} or think=True;
  (b) qwen3:8b; (c) report both the "as-is" and the "fair" flat baseline.

## (f) Fair flat baseline - diagnostics (2026-11-30, 10:36-10:47 UTC, new Colab runtime), seed 100
New prompt variant pv3 = pv2 + "first reason briefly (<=2 sentences), then order", JSON {reasoning, order_quantity},
max 200 tokens. llm_client timeout raised 180 -> 600 s (first 4B pv3 call timed out on cold model load).
| Config | Cost (seed 100) | Zero-order share | Pattern |
|---|---|---|---|
| 4B, original prompt (pv1) | 9,385 | 0.88 | order starvation |
| 4B, + pipeline (pv2) | 11,211 | 0.99 | order starvation |
| 8B, + pipeline (pv2) | 41,615 | 0.01 | CLASSIC BULLWHIP: orders amplify upstream to the 200 cap |
| 8B, + pipeline + reasoning (pv3) | 25,890 | 0.30 | bullwhip, upstream orders 100-200 |
| (HiSup-Extract v2 on S6, mean of 30) | ~994 | - | - |
-> With a stronger model the flat agents show the textbook bullwhip effect (8B orders e.g. [12,200,200,140]
   by week 11 vs demand ~10). This is exactly the mechanism our design removes. Full 30-seed runs queued:
   8B pv3, then 4B pv3 (results_round2.jsonl, names flat_llm_qwen3-8b_t0.2_pv3 / ..._4b_...).

### (f, cont.) Fair flat baseline - 30-seed results (2026-11-30, Kaggle T4x2; 4B re-run 16:12-17:40 UTC)
Sources: per-seed lines printed by run_exp.py (cost, fill) in flat_check/kaggle_pv3_partial_from_cell_output.txt;
full records for 4B seeds 112-129 in flat_check/kaggle_4b_pv3_extra.txt. 8B seeds 100-115 are on Colab Drive
(results_round2.jsonl) and are NOT merged yet (Drive needs a Colab login) -> 8B row below uses seeds 116-129 only.
CVaR95 = mean of the worst ceil(5% of n) seeds.
| Method | n | Cost | CVaR95 | Fill | vs shared POS (same seeds) | wins | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| Shared POS | 30 | 1,077 | - | 0.946 | - | - | - |
| Flat LLM 4B pv3 | 30 | 20,917 | 48,752 | 0.952 | +1,842% | 0/30 | 1.9e-9 |
| Flat LLM 8B pv3 (seeds 116-129) | 14 | 32,542 | 59,158 | 0.909 | +2,653% (POS 1,182) | 0/14 | 1.2e-4 |
| (Flat LLM 4B pv1, from (d)) | 30 | 9,765 | 12,903 | 0.171 | +848% | 0/30 | <0.001 |
IMPORTANT CAVEAT - invalid replies: for 4B pv3 (seeds 112-129) 89-150 of 208 calls per run were INVALID
(mean ~120/208 = 57%); pv1 had 0 invalid. On an invalid reply FlatLLMPolicy falls back to passing the incoming
order upstream. So the 4B pv3 run is largely a pass-through rule plus LLM noise; the "no starvation" (fill 0.95)
comes mostly from the fallback, not from better reasoning. Likely cause: the 200-token cap truncates the
reasoning before the JSON closes. Orders hit the 200 cap in 9/16 checked runs (up to 24 times per run);
cumulative factory BWR up to ~1,370 -> heavy bullwhip.
Before this goes in the paper: (1) check 8B pv3 invalid counts on Drive; (2) re-run a few seeds with a larger
token cap (e.g. 400) or json-schema-constrained output and confirm invalid ~0; (3) report invalid share per method.
Conclusion so far: every flat configuration tried is 9-27x worse than shared POS and 0/30 wins; the failure mode
changes with model/prompt (starvation for 4B pv1/pv2, bullwhip for 8B), but no configuration is competitive.

### (f, cont. 2) Invalid-reply check and fixed token cap (2026-12-01, Kaggle T4x2)
Code: llm_client.py now counts replies cut off by the token cap (done_reason == "length"); FlatLLMPolicy splits invalid
replies into parse/schema errors; run_exp.py has --maxtok (method suffix _mtN). Kaggle patch: 03_Code/hisup/kaggle_patch_maxtok.py.
Colab Drive file (8B pv3 seeds 100-116) now in s6_text_signals/results_round2.jsonl -> 8B row complete (100-115 Drive + 116-129 Kaggle).
| Run (seeds 100-102 unless noted) | Invalid / 208 calls | of which cut off by token cap | Cost per seed | Fill |
|---|---|---|---|---|
| 8B pv3, cap 200 (Drive, seeds 100-116) | 0 on all 17 seeds | 0 | 3,114 - 72,265 | 0.88-0.99 |
| 8B pv3, cap 200 (re-run) | 0 / 0 / 0 | 0 | 36,792 / 83,835 / 45,244 | 0.87-0.90 |
| 4B pv3, cap 200 (re-run) | 144 / 143 / 94 | 145 / 145 / 94 | 29,992 / 23,336 / 46,020 | 0.93-0.96 |
| 4B pv3, cap 512 | 22 / 19 / 14 | 22 / 19 / 14 | 56,076 / 72,300 / 68,652 | 0.93-0.95 |
| 4B pv3, cap 1024 (seed 100) | 13 | 13 | 64,630 | 0.96 |
| 8B pv3, cap 512 | 0 / 0 / 0 | 0 | 45,060 / 62,080 / 68,879 | 0.90-0.91 |
Findings:
1. Every invalid reply is a PARSE error from truncation (schema errors = 0). 8B never hits the cap; 4B pv3 rambles.
2. Raising the cap cuts 4B invalid replies from ~60% to ~6-10%, but some replies never end (still 13 at cap 1024)
   -> residual is a degenerate-generation problem, not the cap. Report as-is with the invalid share.
3. With fewer fallbacks 4B pv3 gets WORSE (cost 56-72k vs 23-46k): the fallback (pass order on) was masking
   bad LLM orders. The cap-200 4B pv3 row therefore flatters the 4B agent.
4. 8B pv3 full 30 seeds: mean 31,279 (median 29,005), CVaR95 71,057, fill 0.919, +2,804% vs shared POS, 0/30 wins,
   Wilcoxon p = 1.9e-9. Orders hit the 200 cap up to 78 times per run; zero-order share ~0.08-0.38.
5. Same seed, same settings, different runs: 8B seed 116 cost 28,310 (Colab) vs 41,658 (Kaggle); 4B seed 100
   32,030 vs 29,992 -> visible run-to-run variation of flat agents (Long et al.'s agent bullwhip), whereas HiSup-Extract
   had Var = 0 over 5 repeats.
Paper reporting: use 8B pv3 (cap 200, 0 invalid) as the "fair flat baseline"; report 4B pv1 (starvation) and 4B pv3
(cap 512, ~8% invalid, fallback share stated) as secondary; always state invalid share per method.

## Round 3 (started 2026-12-01 ~05:45 Dhaka, Kaggle, code = dataset hisup-code v2 = 03_Code/hisup_v4.tgz)
Design (no results yet):
- (g) Per-seed diagnosis of S6-hard: re-run hisup_extract3 for 8b/4b/1.7b WITH traces; analyze_v4.py classifies every
  message (decoy acted on, missed new/update/cancel, wrong action, timing/size/duration error) against the scenario's
  ground truth and attributes each method's cost gap to the oracle to seeds with each error type.
- (h) Abstain rule = self-consistency vote (supervisors_v4.LLMExtractVote): each message read 3x at T=0.7; the plan
  changes only if >=2 of 3 agree on the action (and event_id), and for new/update the numbers agree within +-1 week
  start and +-15 pct points (median used). Otherwise abstain -> keep shared-POS plan for that message.
  Method name hisup_vote3_<model>_t0.7. ~15 LLM calls/run.
- (i) OR->LLM (Baek et al.): ORLLMPolicy; POUT on shared POS (alpha 0.05, ss 24) recommends; one 8b agent per echelon
  sees the recommendation + its assumptions + messages and returns the final order (may override). 208 calls/run.
  Method orllm_qwen3-8b_t0.2 on S6. Reports invalid replies and number of overrides.
Tuned parameters now fall back to DEFAULTS in run_exp.py (seeds 0-9 values) when a cloud session has no tuned file.

### Round 3 results so far (read 2026-12-01 00:45 UTC)
S6-hard, 30 seeds (shared POS 1,027, oracle ~927 on this run; extract3 = single read at T=0.2, vote3 = 3 reads at T=0.7):
| Method | Cost | vs oracle | vs shared POS | abstained msgs/run | seeds with no message error |
|---|---|---|---|---|---|
| Extract 1.7b | 1,065 | +139 | +38 | 0 | 0 |
| Extract 4b | 1,013 | +86 | -15 | 0 | 9 |
| Extract 8b | 992 | +65 | -36 | 0 | 13 |
| Vote3 1.7b | 1,066 | +140 | +39 | 0.53 | 0 |
| Vote3 4b | 949 | +22 | -79 | 0.47 | 7 |
| Vote3 8b | 947 | +20 | -80 | 0.13 | 13 |
(Extract re-runs reproduce round 2 exactly: 8b 992.)
(g) Diagnosis - what costs money:
- 1.7b: acts on decoys in all 30 seeds (69 decoy messages acted on) -> 100% of its gap. Voting does NOT fix it (73):
  the small model is CONSISTENTLY wrong, so self-consistency cannot detect it.
- 8b (extract): main error is wrong_action new->update (12 messages; seeds with it carry 58% of the positive gap),
  i.e. a NEW announcement is treated as an update of an existing event, overwriting it; then size errors (56%).
  Decoys almost never (2). Missed messages 0. The 13 error-free seeds are only +16 above the oracle.
- 4b: size and duration errors + new->update; no decoys.
(h) Vote3 for 4b/8b recovers ~78-80% of the oracle's gain (oracle -100 vs POS; vote -79/-80). CONFOUND: vote uses
  T=0.7 while extract uses T=0.2 -> ablation queued: extract3 at T=0.7 (single read) for 8b and 4b, plus Wilcoxon p-values.
(i) OR->LLM 8b on S6, first 3 seeds: cost 7,332 / 93,368 / 41,145, invalid 0, overrides 89-166 of 208 decisions.
  The LLM overrides the OR recommendation in 43-80% of decisions and re-creates heavy bullwhip (shared POS ~1,000).
  Running all 30 seeds.

### Round 3 final (2026-12-01, all 30 seeds; Wilcoxon signed-rank vs shared POS; cvar2 = mean of worst 2 seeds)
S6-hard:
| Method | Cost | cvar2 | vs shared POS | wins/30 | p |
|---|---|---|---|---|---|
| Fixed POUT | 2,831 | 4,105 | +175.6% | 0 | 1.9e-9 |
| Shared POS | 1,027 | 1,681 | - | - | - |
| Extract 1.7b (1 read, T=0.2) | 1,065 | 1,816 | +3.7% | 17 | 0.92 |
| Extract 4b (1 read, T=0.2) | 1,013 | 1,632 | -1.4% | 20 | 0.40 |
| Extract 4b (1 read, T=0.7) | 981 | 1,560 | -4.6% | 19 | 0.18 |
| Extract 8b (1 read, T=0.2) | 992 | 1,575 | -3.5% | 19 | 0.29 |
| Extract 8b (1 read, T=0.7) | 985 | 1,575 | -4.1% | 19 | 0.22 |
| Vote3 1.7b (3 reads, T=0.7) | 1,066 | 1,784 | +3.8% | 16 | 0.94 |
| **Vote3 4b (3 reads, T=0.7)** | **949** | **1,375** | **-7.7%** | 22 | **0.033** |
| **Vote3 8b (3 reads, T=0.7)** | **947** | **1,385** | **-7.8%** | 21 | **0.045** |
| Oracle (perfect reading) | 927 | 1,340 | -9.8% | 22 | 0.009 |
ANSWER to the confound: temperature 0.7 alone gives -4.1/-4.6%; voting adds another ~3.5 pp -> about 45% of the
vote gain is the vote itself, the rest the higher temperature. Vote3 4b/8b reach ~78-80% of the oracle's gain and are
the first HiSup variants significant at 5% on realistic messages (p 0.03/0.045; NOTE several comparisons were made ->
report as such, or confirm on a fresh seed set 130-159).
1.7b: no benefit from voting (consistently acts on decoys) -> abstention by self-consistency cannot fix a model that
is confidently wrong; small models need a different safeguard (e.g. decoy filter / relevance classifier).
S6, OR->LLM (8b, Baek-style), 30 seeds: mean 26,826 (median 14,665), cvar2 118,600, fill 0.932, overrides 99.3 of
208 decisions (48%), invalid 0, +2,390% vs shared POS, 1/30 wins, p = 3.7e-9. Cost correlates with override count
(r = 0.69). Letting the LLM override the OR order re-introduces bullwhip: the OR->LLM design that wins in Baek et al.'s
single-echelon setting fails in the multi-echelon beer game. Strong answer to "why not OR->LLM?".

## Round 4 (2026-12-01 07:00-09:20 UTC, Kaggle, code hisup_v5.tgz): fresh-seed confirmation + new->update fix
voten = vote3 + event names in the planned-event list + explicit rule "update only if the message refers back to an
event already on the list" (supervisors_v4.V5_SYSTEM). All 30 seeds per row; Wilcoxon vs shared POS on the same seeds.
| Seeds | Method | Cost | cvar2 | vs shared POS | wins | p |
|---|---|---|---|---|---|---|
| 130-159 (fresh) | Shared POS | 987 | 1,317 | - | - | - |
| 130-159 | Oracle | 931 | 1,291 | -5.6% | 19 | 0.041 |
| 130-159 | Extract 8b (1 read, T=0.2) | 957 | 1,584 | -3.0% | 17 | 0.14 |
| 130-159 | Vote3 4b | 933 | 1,241 | -5.4% | 22 | 0.036 |
| 130-159 | Vote3 8b | 955 | 1,584 | -3.2% | 18 | 0.17 |
| 130-159 | Voten 4b (name fix) | 926 | 1,212 | -6.2% | 19 | 0.014 |
| 130-159 | Voten 8b (name fix) | 971 | 1,879 | -1.6% | 19 | 0.067 |
| 100-129 | Shared POS / Oracle | 1,027 / 927 | | - / -9.8% | | |
| 100-129 | Vote3 4b / 8b (round 3) | 949 / 947 | | -7.7% / -7.8% | 22 / 21 | 0.033 / 0.045 |
| 100-129 | Voten 4b (name fix) | 965 | 1,494 | -6.1% | 20 | 0.061 |
| 100-129 | Voten 8b (name fix) | 954 | 1,465 | -7.1% | 22 | 0.033 |
Findings:
1. Fresh seeds have less headroom (oracle only -5.6% vs -9.8% on 100-129).
2. Vote3 4b REPLICATES: -5.4%, p=0.036, cost equal to the oracle (+2). Vote3 8b does NOT replicate significance
   (-3.2%, p=0.17); its gap is again mostly new->update (15 messages) and one large size error (seed 150).
3. Name fix (voten): halves the new->update rate per seed (8b 15/60 seeds-worth vs 15/30; 4b 6/60 vs 6/30) but the
   cost effect is mixed: 4b fresh -6.2% (p=0.014, best), 4b original -6.1% (vs -7.7% before); 8b original -7.1%
   (vs -7.8%), 8b fresh -1.6% with a worse tail. Side effect: 8b with the new prompt acts on decoys (9 messages, 6
   seeds) where it did not before -> the extra rule text distracts the 8b model.
4. Honest summary: across 4 independent (model x seed-set) checks, 3-reading self-consistency with 4b is significant
   on both seed sets (-7.7% p=0.033; -5.4% p=0.036); 8b is significant on one of two. No single variant beats vote3
   everywhere. Suggested paper method: vote3 (simple), with 4b as the main small-model result; name fix as an
   ablation. Pooled 60-seed tests need the round-3 per-seed results (lost with that Kaggle session) -> re-run vote3
   on 100-129 if a pooled test is wanted.

## Round 5 (2026-12-01 ~10:00-10:56 UTC, Kaggle, code hisup_v6.tgz): decoy filter + real-LLM replay through both executors
Design: fvote3 = checklist filter before voted extraction (supervisors_v6.LLMFilterVote; code combines
refers_to_planned OR (future AND confirmed AND our_product AND our_market), majority of 3) -> vote3 extraction.
Every run saves its weekly plans; replay_plans.py / k5.py replays them through BOTH executors (no extra LLM calls).
S6-hard seeds 100-129 (transcript: round5_filter/kaggle_round5_cell_output.txt):
| Method | inst cost | inst vs POS (p) | ech cost | ech vs POS (p) | share of oracle gain (ech) | decoys acted | missed real msgs |
|---|---|---|---|---|---|---|---|
| Shared POS | 1,027 | - | 852 | - | - | - | - |
| Oracle | 927 | -9.8% | 753 | -11.6% | 1.00 | 0 | 0 |
| Vote3 1.7b | 1,104 | +7.4% (0.44) | 858 | +0.8% (0.96) | <0 | 76 | 13 |
| Filter+vote3 1.7b | 1,055 | +2.7% (0.78) | 822 | -3.5% (0.086) | 0.30 | 16 | 14 |
| **Vote3 4b** | 946 | -7.9% (0.022) | **757** | **-11.2% (<0.001)** | **0.96** | 0 | 14 |
| Filter+vote3 4b | 979 | -4.7% (0.069) | 776 | -8.9% (<0.001) | 0.77 | 0 | 48 |
Findings:
1. REAL-LLM confirmation of the executor result: vote3 4b with the echelon executor reaches 757 vs oracle 753 - 96% of
   the perfect-reading gain (-11.2%, 25/30 wins, p<0.001), vs 80% with the installation executor. The simulated-reader
   prediction (~85%) was conservative.
2. Vote3 4b (inst) reproduces round 3 (946 vs 949) -> extraction results are stable across sessions.
3. The filter does what it was built for on 1.7b: decoy actions 76 -> 16 (-79%), cost moves from +0.8% to -3.5%
   (ech, p=0.086, not significant). 1.7b still makes many update/cancel and size errors -> still not usable.
4. The filter HURTS 4b: it blocks real messages (missed new 20, update 18, cancel 10 vs 11/3/0 without filter);
   4b had no decoy problem to fix. -> Use the filter only for models that act on decoys, or redesign it as a gate on
   'new' actions only (updates/cancels bypass it). Not part of the main method.
5. Paper method = vote3 (4b) + echelon executor. Filter = small-model ablation.

## FINAL RUN (2026-12-01 11:20-13:05 UTC, Kaggle, frozen code hisup_v6.tgz) - paper numbers
Raw: 04_Experiments/final/final_results.jsonl(.gz) (all reader runs incl. round 5). Analysis: 03_Code/hisup/final_analysis.py
-> final/table_main.{md,json}, pairwise.json, extraction_variance.json; figures final_figures.py -> fig_main, fig_sensitivity.
Single-read traces store only answers; final_analysis.rebuild_v3 re-applies the update rule (replay reproduces recorded cost exactly).
S6-hard, seeds 100-159 (60), replay through both executors, Wilcoxon vs shared POS (same executor), Holm over 20 tests:
| Reader | Executor | Cost | vs POS [95% CI] | wins | Holm p | oracle share |
|---|---|---|---|---|---|---|
| Shared POS / Oracle | inst | 1,007 / 929 | oracle -7.7% | 41 | 0.009 | 1 |
| Shared POS / Oracle | ech | 842 / 743 | oracle -11.8% | 53 | <0.001 | 1 |
| Vote3 4b | ech | 742 | -11.9% [-14.6,-9.0] | 49 | <0.001 | 1.01 |
| Vote3 4b | inst | 939 | -6.7% | 44 | 0.017 | 0.86 |
| Vote3 8b | ech / inst | 762 / 951 | -9.4% / -5.6% | 50 / 39 | <0.001 / 0.107 | 0.80 / 0.72 |
| Single read 4b T0.2 | ech / inst | 757 / 983 | -10.0% / -2.4% | | <0.001 / 0.41 | |
| Single read 4b T0.7 | ech / inst | 768 / 970 | -8.8% / -3.7% | | <0.001 / 0.30 | |
| Single read 8b T0.7 | ech / inst | 762 / 954 | -9.4% / -5.3% | | <0.001 / 0.17 | |
| Vote3 1.7b | ech | 846 | +0.5% | | 1.00 | |
| Filter+vote3 1.7b | ech | 799 | -5.0% | 45 | 0.032 | 0.43 |
Seed blocks (vote3 4b, ech): 100-129 -11.2%, 130-159 -12.6% (both p<1e-4). Vote3 4b vs oracle (ech): 742 vs 743, p=0.63.
Voting vs single read (T0.7): 4b ech -3.4% p=0.008; 8b no effect (p=0.55).
Errors (60 seeds, 435 msgs): 1.7b decoys 150 -> 30 with filter; vote3 4b: 33 'missed' (=abstentions), 14 wrong action, 47 number errors.
Run-to-run (vote3 4b repeat, seeds 100-129): identical weekly plans 47% of seeds; cost CV 2.0% (ech), 2.4% (inst), max 9.9%.
Cell B (flat 8b pv3 + OR->LLM 8b on S6-hard, 60 seeds) running - to be added.
Cell B (2026-12-02, Kaggle commit "hisup-cellB-baselines" v1, 7.3 h, all blocks rc 0, 0 invalid replies) - raw final/final_results_B.jsonl(.gz):
| Method (S6-hard, 60 seeds) | Mean cost | Median | Tail | Fill | Factory BWR | vs shared POS (inst) | wins | calls |
|---|---|---|---|---|---|---|---|---|
| Flat LLM agents qwen3:8b pv3 | 29,919 | 27,038 | 68,940 | 0.910 | 1,118 | +2,871% [+2,482,+3,264] | 0/60 | 208 |
| OR->LLM qwen3:8b | 26,645 | 19,194 | 99,242 | 0.945 | 926 | +2,546% [+1,963,+3,166] | 1/60 | 208 |
| HiSup vote3 4b + echelon (ref.) | 742 | 733 | 983 | 0.968 | 0.35 | -26.3% | 60/60 | 22 |
Flat: zero-order share 27.5%, orders hit the 200 cap in 56/60 runs. OR->LLM overrides 49.7% of recommendations; r(overrides, cost) = 0.63.
