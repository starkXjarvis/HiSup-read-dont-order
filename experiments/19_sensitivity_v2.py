"""19 - Sensitivity analysis with 60-path tuning, fixed and tuned views

Output: sensitivity_v2.json
Usage:  python experiments/19_sensitivity_v2.py 
Runs hisup/sensitivity_v2.py unchanged (all outputs go to results/revision/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "sensitivity_v2.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "sensitivity_v2.py"), run_name="__main__")
