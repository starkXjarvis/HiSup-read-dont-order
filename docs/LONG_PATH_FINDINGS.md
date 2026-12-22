# Task 2.18 - OR baselines on Long et al.'s exact evaluation path (2026-12-01, CPU)
Code: 03_Code/hisup/long_path.py; raw: long_mit_path.json.
Path (Long et al. 2026 v2, sec 5.1 "Evaluation protocol"): standard MIT Beer Game demand D = (4,4,4,4,8,...,8), 25 weeks;
holding 0.5, backorder 1.0, order lead 1, shipping lead 2 (their App. B.2 prompt). Our env: initial on-hand 12,
pipelines filled with 4 (classic game) - their exact initial state is not stated in the paper (check their code /
infotheorylab.github.io/beer-game before claiming exact equality).
Fair protocol: OR parameters tuned on Long et al.'s TRAINING curriculum (Poisson(lambda), lambda~U(5,20), 50 paths of
25 weeks), never on the test path. Cost-only tuning (no fill constraint), as in their objective.

| Policy | Info | Cost (25 wk) | Retailer fill | Factory BWR | Cost if tuned on the path itself |
|---|---|---|---|---|---|
| OUT (alpha = 1) | local | 3,045 | 0.54 | 188 | - |
| POUT (alpha 0.05, ss 30) | local, no sharing | 576 | 0.92 | 0.61 | 311 |
| POUT (alpha 0.05, ss 12) | shared POS | 609 | 0.90 | 0.89 | 278 |
| Echelon POUT (alpha 0.1, ss 0) | shared + echelon | 522 | 0.90 | 4.69 | 306 |
| Long et al.: Qwen-3 4B flat agents (best inference-time config) | | 1,585 (CV 26%) | | | |
| Long et al.: Qwen-3 4B after GRPO post-training | | 952 (CV 13%) | | | |
| Long et al.: human teams (25-week games) | | 6,739 avg | | | |

## Findings
1. Simple OR policies tuned on unrelated random demand cost 522-609 on the MIT path: 38-45% below Long et al.'s
   GRPO-trained Qwen-3 4B (952) and 62-67% below their best untrained Qwen-3 4B setup (1,585), with zero run-to-run
   variance. Classic OUT (3,045) is in the human range, which reproduces the textbook bullwhip.
2. Implication for positioning: LLM beer-game papers benchmark against humans; tuned OR baselines are far stronger.
   Our design keeps the OR policy in charge of orders, which is why it inherits this cost level.
3. Caveats: (a) possible differences in initial state / event order between our env and theirs -> state the
   assumption or align with their code; (b) costs are from a single deterministic path; (c) the 'tuned on path'
   column is optimistic (in-sample) and only bounds what OR can reach.
