# S6 -- demand changes announced in text: results (overnight run, 2026-11-30)
Setup: 4-echelon beer game (holding 0.5, backorder 1, order lead 1, shipping lead 2), 52 weeks, base demand
N(8,1.5); 2-3 real events per run (promotion, holiday, local event, store closure, competitor discount;
+40..+80% or -30..-45% for 3-6 weeks) announced 2-4 weeks ahead in text + 2-3 decoy messages.
Tuned on seeds 0-9, tested on seeds 100-129 (30). Service target: retailer fill rate >= 95%. LLM: qwen3:4b (Ollama, Colab T4).
Sources: Google Drive MyDrive/SupplyChain_Colab/results/04_Experiments/s6_text_signals/ (summary.csv, llm_run.log,
results.jsonl). v2/think per-seed numbers were transcribed from llm_run.log -> colab_log_transcribed_v2_think.json.

## Main table (30 test seeds unless noted)
| Method | What the supervisor uses | Cost mean | CVaR95 | Fill | LLM calls/run |
|---|---|---|---|---|---|
| Fixed POUT, no sharing | local orders | 2,835 | 3,966 | 0.957 | 0 |
| Reactive adaptive alpha | local + trend rule | 3,651 | 4,976 | 0.944 | 0 |
| Shared POS demand (baseline) | customer demand shared | 1,077 | 1,639 | 0.946 | 0 |
| HiSup-Direct (LLM sets alpha & safety stock) | POS + text, LLM decides parameters | 1,272 (sd 557) | 2,778 | 0.945 | 16.6 |
| HiSup-Extract v1 (T=0.7) | POS + LLM reads text -> planned demand | 1,033 | 1,688 | 0.947 | 4.9 |
| **HiSup-Extract v2 (evidence-first prompt, T=0.2)** | same | **994** | **1,386** | **0.952** | ~4.9 |
| HiSup-Extract v2 + thinking (21 seeds only) | same | 1,049 (pos 1,049 on same seeds) | 1,663 | 0.952 | ~4.9 |
| Oracle (true announced events) | POS + perfect text | 994 | 1,386 | 0.952 | 0 |

## Findings
1. HiSup-Extract v2 reproduced the oracle EXACTLY on 30/30 seeds: it detected every real announcement, ignored every decoy,
   and extracted start week, duration and % change correctly. vs shared POS: -5.0% mean cost (-7.7% on averages),
   -15% CVaR95, higher fill (0.952 vs 0.946), wins 21/30 seeds, Wilcoxon p = 0.020. Cost: ~5 LLM calls per 52-week run.
2. Prompt design mattered more than "thinking": v1 (relevance first, T=0.7) had recall 0.38; v2 (explicit relevance definition,
   evidence sentence before the decision, T=0.2) reached the oracle. Enabling qwen3 thinking made it WORSE (equal to POS baseline
   on 21 seeds, several large misses, e.g. seed 116: 1,729 vs 1,209) -- probably over-long reasoning/truncation; check traces.
3. LLM as direct parameter-setter (HiSup-Direct) is WORSE than no LLM at all (+18% mean cost, +70% CVaR95, 3x more LLM calls)
   and highly variable across seeds. -> Supports the paper's core claim (gap G3): use the LLM for PERCEPTION of unstructured
   information and keep the numbers in the OR policy.
4. Shared POS demand is the dominant lever (-62% vs no sharing); all LLM claims must be stated relative to it.

## Caveats (must address before submission)
- Messages are templated with explicit week numbers and percentages -> extraction is easy. Need a harder text set:
  relative timing ("next month", "after the holidays"), ranges/vague sizes ("strong uplift"), conflicting updates/cancellations,
  messages in other styles (email, news), and some messages whose effect differs from the announcement.
- Agent-bullwhip repeats (r1-r4) did not run: the free Colab runtime disconnected for inactivity at ~05:48.
  With T=0.2 and v2 the decisions may be nearly deterministic -> expect very low agent bullwhip; must be measured.
- Thinking run incomplete (21/30). Flat-LLM-agents baseline (Long et al. prompt) still to run.

## Next runs (need the user's Colab session; Drive re-mount needs a permission click)
1. Agent-bullwhip repeats: extract v2 r1-r4 (~15 min) and Direct r1-r2 on 10 seeds.
2. Harder message set (S6-hard) + a larger/smaller model comparison (qwen3:1.7b, qwen3:8b).
3. Flat LLM agents baseline (~3 h).
