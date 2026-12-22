# HiSup — LLMs that *read*, OR policies that *order*

Code, data and analysis for the paper **"Read, Don't Order: A Hybrid LLM–Operations Research Framework for Reliable Multi-Echelon Inventory Control"** (Hasan, Shoshe and Sarwar).

## The idea

When an LLM places orders directly in a multi-echelon supply chain (one agent per stage, like the beer game), the orders are unstable from run to run. This instability is called "agent bullwhip". These agents also lose badly to simple OR policies.

HiSup splits the job:

1. **The LLM reads.** It turns free-text business messages into a short list of demand events: new, update or cancel, each with a start week, a duration and a % change. Messages include promotions, closures, reschedules and cancellations, as well as decoys that look relevant but are not.
2. **An OR policy orders.** A deterministic proportional order-up-to (POUT) policy places every order from that event list. The best version is an echelon (Clark–Scarf) POUT.

Because the LLM never chooses an order quantity, its randomness cannot reach the orders.

## Headline results (revised protocol, S6-hard, test seeds 100–159)

Executors are tuned on 60 training paths (seeds 0–59) for minimum cost subject to a **95% immediate retailer fill rate** (backlog served first). "Fixed view": the no-text reference uses the same text-tuned parameters as the readers (primary). "Tuned view": the no-text reference uses its own parameters.

| Design (echelon POUT unless noted) | Mean cost | Fill | vs no text, fixed view [95% CI] | vs no text, tuned view |
|---|---|---|---|---|
| No text (text-tuned parameters) | 953 | 0.905 | – | – |
| No text (own parameters) | 1,238 | 0.953 | – | – |
| Oracle reader (perfect extraction) | 890 | 0.966 | −6.6% [−9.1, −4.1] | −28.1% |
| **HiSup: qwen3:4b, 3-read vote** | **897** | 0.958 | **−5.9% [−8.4, −3.2]**, Holm p = 0.002 | −27.5% |
| Rule-based reader (template-aware) | 901 | 0.966 | −5.4% [−8.2, −2.5] | −27.2% |
| Vote3 gemma3:4b (second family) | 969 | 0.955 | +1.6% [−2.1, +5.5] | −21.8% |
| Flat LLM agents, qwen3:8b, limit 200 | 29,919 | 0.766 | 33× HiSup | |
| OR→LLM, qwen3:8b, limit 200 | 26,645 | 0.784 | 30× HiSup | |

- HiSup's mean cost is within [−0.6%, +2.3%] of perfect extraction (paired 90% interval, exploratory equivalence analysis).
- Confirmation block (seeds 160–219, run once): −11.6% vs no text, oracle −11.2%.
- Held-out phrasing (S6-para): the frozen rule-based reader misses all 225 real messages (0.0%); Vote3 qwen3:4b keeps −3.2% [−6.1, −0.2], about half of the oracle's gain. Vote3 8B and gemma3 do not.
- Installation (decentralised) POUT: reading *raises* cost (oracle +2.3%), so the executor matters as much as the reader.
- With a 60-unit order limit and Long et al.'s budget guardrail, LLM-ordering designs still cost 14–24× HiSup on the same 30 paths.
- Agent bullwhip (run-to-run order variance): HiSup 0.46–0.67 units² per echelon vs 379–2,441 for flat agents.

Paper tables and figures: `results/revision/` (`table_readers.md`, `revision_extra.json`, `agent_bullwhip.json`, `llm_ordering_v7.json`, `sensitivity_v2.json`, `Fig2.pdf`, `Fig3.pdf`).

> **Note on the fill rate (Dec 2026).** Earlier versions of `env.py` counted `min(D_t, shipped_t)` as filled demand, which also counts shipments that clear backlog. The current definition is the immediate fill rate `min(D_t, max(0, shipped_t − backlog_{t−1}))`; the old measure is still logged as `filled_customer_gross`. Files in `results/final/`, `results/executor_compare/` and the docs logs were produced with the old definition and are kept for the record; all paper numbers come from `results/revision/`.

## Repository layout

```
hisup/          library: environment, policies, executors, scenarios, LLM client, readers (supervisors*), analysis modules
experiments/    numbered scripts 01-13, run in this order to reproduce the study (thin wrappers around hisup/)
analysis/       helper analysis scripts (per-round summaries, message-level error classes, flat-agent diagnostics)
kaggle/         notebooks for the GPU runs (Kaggle "Save & Run All" commits, 2x T4)
results/        all results: raw per-seed files (.jsonl.gz, with LLM traces), tables, figures
docs/           research design and the experiment log of every round
```

### Main modules (`hisup/`)

| File | What it is |
|---|---|
| `env.py` | 4-echelon serial beer game (holding 0.5, backorder 1.0, order lead 1, shipping lead 2) |
| `policies.py` | OUT / installation POUT with a demand-multiplier plan |
| `executors.py` | Echelon POUT (Clark–Scarf echelon inventory position, MMFE-style planned demand) |
| `scenarios.py` | S1–S5 demand scenarios (classic step, stationary, seasonal, shock, jump-diffusion) |
| `scenario_text.py` | S6: templated text announcements + decoys |
| `scenario_text_hard.py` | S6-hard: realistic messages (relative timing, vague sizes, updates, cancellations, tricky decoys) with ground truth |
| `llm_client.py` | Ollama client (JSON-schema output, token cap, usage counters) |
| `supervisors.py` | Round 1 readers: HiSup-Direct (LLM sets parameters), HiSup-Extract v1/v2, oracle, shared POS |
| `supervisors_v3.py` | Extract v3 (new/update/cancel schema) and flat LLM agents (prompt variants pv1–pv3) |
| `supervisors_v4.py` | **Vote3** (3-read self-consistency with abstention), name-fix variant, OR→LLM |
| `supervisors_v6.py` | Checklist decoy filter before voted extraction (small-model safeguard) |
| `run_exp.py` | Main experiment runner for all LLM methods |
| `scenario_text_para.py` | S6-para: held-out phrasings of S6-hard (same demand, events and weeks; new wording) |
| `rule_reader.py` | Template-aware rule-based reader (frozen before S6-para; md5 in `results/rule_reader_FROZEN.md5`) |
| `revision_cpu.py`, `retune60.py` | Replay simulator for the revised protocol; 60-path tuning |
| `revision_tables.py`, `revision_extra.py`, `agent_bullwhip.py`, `repeats_spread.py`, `sensitivity_v2.py`, `long_path_v4.py`, `revision_figures.py` | Revised tables, equivalence intervals, agent bullwhip, sensitivity, MIT path, figures |
| `decode_rows_v4.py`, `decode_rows_v4b.py` | Rebuild revision GPU results from the copied Kaggle log rows |
| `exec_compare.py`, `replay_plans.py` | Executor comparison; replay of saved LLM plans through any executor |
| `final_analysis.py`, `final_baselines.py`, `final_figures.py` | Paper tables, statistics and figures |

## Reproducing the study

### 1. Install

```bash
python -m pip install -r requirements.txt      # Python 3.10+
```

Steps marked CPU run on any laptop in seconds to minutes. Steps marked GPU need [Ollama](https://ollama.com) with `qwen3:1.7b`, `qwen3:4b`, `qwen3:8b` and `gemma3:4b`. We ran them on Kaggle (free, 2× T4); see `kaggle/`.

### 2. Run the steps in order

| Step | Script | Hardware | What it produces |
|---|---|---|---|
| 01 | `experiments/01_classical_baselines.py` | CPU | OUT vs POUT on S1–S5 |
| 02 | `experiments/02_service_constrained_baselines.py` | CPU | POUT with fill ≥ 95% |
| 03 | `experiments/03_pilot_reactive_supervisor.py` | CPU | Reactive rule (negative result) |
| 04 | `experiments/04_pilot_informed_supervisor.py` | CPU | Informed supervisor upper bound |
| 05 | `experiments/05_s6_text_signals_round1.py tune\|eval\|summary` | CPU / GPU | Round 1 on S6 |
| 06 | `experiments/06_llm_experiments.py eval --scen hard --llm vote --model qwen3:4b --temp 0.7 --seeds 100-159` | GPU | Any LLM method; raw lines in `results/s6_hard_messages/results.jsonl` |
| 07 | `experiments/07_executor_comparison.py hard` | CPU | Executor choice, oracle and simulated readers |
| 08 | `experiments/08_sensitivity_analysis.py` | CPU (~5 min) | Sensitivity (needs 07) |
| 09 | `experiments/09_long_mit_path.py` | CPU | OR baselines on Long et al.'s MIT path |
| 10 | `experiments/10_replay_plans.py results/round5_filter/round5_results.jsonl.gz` | CPU | Replay saved LLM plans through both executors |
| 11 | `experiments/11_final_analysis.py results/final/final_results.jsonl.gz` | CPU (~5 min) | Tables 1–3, pairwise tests, run-to-run variance |
| 12 | `experiments/12_final_baselines_table.py results/final/final_results_B.jsonl.gz` | CPU | Table 4 (flat agents, OR→LLM) |
| 13 | `experiments/13_final_figures.py` | CPU | Figures 1–2 (needs 08 and 11) |

**You don't need to re-run the GPU steps to reproduce the tables.** Steps 07–13 run on the saved raw files in `results/`, and they reproduce `results/final/table_main.md` exactly.

### 2b. Revision pipeline (paper numbers; CPU, about 15 minutes in total)

```bash
F="results/final/final_results.jsonl.gz results/final/final_results_B.jsonl.gz results/round5_filter/round5_results.jsonl.gz results/revision/gpu_v7/v7_hard.jsonl.gz results/revision/gpu_v7/v7_para.jsonl.gz results/revision/gpu_v7/v7_para2.jsonl.gz"
python experiments/14_retune_60_paths.py hard                # params_train60_hard.json (95% immediate fill)
python experiments/16_revision_tables.py $F                  # readers, both views, both executors, Holm
python experiments/17_revision_extra.py $F                   # equivalence intervals, pairwise tests, max orders
python experiments/18_agent_bullwhip.py results/final/final_results.jsonl.gz results/final/final_results_B.jsonl.gz results/revision/gpu_v7/v7_hard.jsonl.gz results/revision/gpu_v7/llm_order_v7.jsonl.gz
python experiments/19_sensitivity_v2.py                      # cost ratio, lead time, noise
python experiments/20_long_path_v4.py                        # MIT path of Long et al.
python experiments/21_revision_figures.py results/revision   # Fig2, Fig3
```

The GPU runs of the revision (`kaggle/03_revision_v7_commit.ipynb`: repeats, seeds 160–219, S6-para, gemma3:4b, LLM ordering with limit 60 and budget) were copied from the live Kaggle log; `results/revision/gpu_v7/kaggle_v4_rows*.txt` are those copies and `hisup/decode_rows_v4.py`, `hisup/decode_rows_v4b.py` rebuild the `.jsonl` files from them (every rebuilt event plan is checked against the logged final plan).

### 3. GPU runs on Kaggle

1. Package the library: `tar czf hisup.tgz -C hisup .`, then upload it as a private Kaggle dataset.
2. Import `kaggle/01_reader_runs_commit.ipynb` (every reader) or `kaggle/02_baselines_commit.ipynb` (flat agents and OR→LLM).
3. Attach the dataset, choose GPU T4 ×2 with Internet on, and use **Save Version → Save & Run All (Commit)**.
4. Download `final_results*.jsonl.gz` from the Output tab into `results/final/`.

The commit runs on Kaggle's servers, keeps its output, and has a built-in time guard so it never hits the 12-hour limit.

## Experimental protocol

- **Seeds:** executor parameters are tuned on seeds 0–59 (minimum cost subject to immediate retailer fill ≥ 95%; seeds 0–9 in the first version). Tests use seeds 100–159; block 130–159 was held out until the method was fixed, and seeds 160–219 were used once for confirmation.
- **Paired comparisons:** every method is compared with shared POS on the same seeds and the same executor, using the Wilcoxon signed-rank test.
- **Corrections and intervals:** p-values are Holm-corrected within each view over all readers and the oracle under both executors; 95% intervals are paired bootstrap (4,000 resamples, a fixed seed per comparison).
- **Replay:** the LLM reader's output does not depend on the orders. So each run's weekly event plans are stored and replayed through both executors without new LLM calls. Replay reproduces the recorded cost exactly.
- **Error analysis:** every message decision is classified against ground truth (decoy acted on, missed, wrong action, timing/size/duration error).

## Results data

| File | Content |
|---|---|
| `results/final/final_results.jsonl.gz` | Final run, all LLM readers, seeds 100–159, with traces (one JSON line per method × seed) |
| `results/final/final_results_B.jsonl.gz` | Flat 8B agents and OR→LLM on S6-hard, 60 seeds |
| `results/final/table_main.md`, `pairwise.json`, `extraction_variance.json`, `table_baselines.json` | Paper tables |
| `results/executor_compare/` | Executor comparison and sensitivity |
| `results/round5_filter/` | Round 5: decoy filter (30 seeds) |
| `results/s6_text_signals/`, `results/s6_hard_messages/` | Earlier rounds (S6 round 1, S6-hard baselines, flat-agent checks) |
| `docs/experiment_log_*.md` | Full log of every round: design, results, decisions. Paths in the logs refer to the original working folders. |

## Citation

Hasan, N., Shoshe, M. K. A., Sarwar, F. *Read, Don't Order: A Hybrid LLM–Operations Research Framework for Reliable Multi-Echelon Inventory Control.* Submitted to Operations Research Forum (2026).
