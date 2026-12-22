"""02 - Phase 1 - POUT tuned with retailer fill >= 95%

Shows one fixed smoothing setting cannot serve calm and peak periods.
Output: results/phase1_baselines/pout_constrained_fill95.csv

Usage:  python experiments/02_service_constrained_baselines.py 
Runs hisup/run_baselines_constrained.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "run_baselines_constrained.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "run_baselines_constrained.py"), run_name="__main__")
