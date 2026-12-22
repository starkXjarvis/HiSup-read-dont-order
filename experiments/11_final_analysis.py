"""11 - Final paper analysis - Tables 1-3, pairwise tests, run-to-run variance

Replays every final LLM run through both executors; Holm-corrected Wilcoxon tests, bootstrap CIs, error classes.
Output: results/final/table_main.{md,json}, pairwise.json, extraction_variance.json

Usage:  python experiments/11_final_analysis.py results/final/final_results.jsonl.gz
Runs hisup/final_analysis.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "final_analysis.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "final_analysis.py"), run_name="__main__")
