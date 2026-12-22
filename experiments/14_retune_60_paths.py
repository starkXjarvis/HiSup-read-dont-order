"""14 - Re-tune both executors on 60 training paths

Grid search on seeds 0-59 (fill >= 95%), with and without text. Output: params_train60_hard.json
Usage:  python experiments/14_retune_60_paths.py 
Runs hisup/retune60.py unchanged (all outputs go to results/revision/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "retune60.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "retune60.py"), run_name="__main__")
