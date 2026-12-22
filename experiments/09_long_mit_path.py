"""09 - External reference - Long et al. (2026) MIT demand path (4,4,4,4,8,...)

OR policies tuned on Long et al.'s training curriculum, evaluated on their evaluation path.
Output: results/long_path/long_mit_path.json

Usage:  python experiments/09_long_mit_path.py 
Runs hisup/long_path.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "long_path.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "long_path.py"), run_name="__main__")
