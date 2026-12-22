"""20 - MIT path with the curriculum of Long et al. v4

Output: results/long_path/long_mit_path_v4curriculum.json
Usage:  python experiments/20_long_path_v4.py 
Runs hisup/long_path_v4.py unchanged (all outputs go to results/revision/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "long_path_v4.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "long_path_v4.py"), run_name="__main__")
