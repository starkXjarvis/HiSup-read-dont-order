"""01 - Phase 1 - OUT vs POUT on scenarios S1-S5

Tunes OUT/POUT on training seeds 0-9 (cost only) and evaluates on seeds 100-129.
Output: results/phase1_baselines/baselines_summary.csv

Usage:  python experiments/01_classical_baselines.py 
Runs hisup/run_baselines.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "run_baselines.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "run_baselines.py"), run_name="__main__")
