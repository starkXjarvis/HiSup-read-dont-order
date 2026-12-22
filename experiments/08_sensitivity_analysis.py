"""08 - Sensitivity - cost ratio, lead time, demand noise

Re-tunes and tests both executors in 7 settings (needs step 07 first).
Output: results/executor_compare/sensitivity_hard.json

Usage:  python experiments/08_sensitivity_analysis.py 
Runs hisup/sensitivity.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "sensitivity.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "sensitivity.py"), run_name="__main__")
