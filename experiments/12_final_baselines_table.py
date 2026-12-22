"""12 - Final paper analysis - Table 4 (flat LLM agents and OR->LLM vs shared POS)

Output: results/final/table_baselines.json

Usage:  python experiments/12_final_baselines_table.py results/final/final_results_B.jsonl.gz
Runs hisup/final_baselines.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "final_baselines.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "final_baselines.py"), run_name="__main__")
