"""analysis - Message-level error classes vs ground truth (decoy, missed, wrong action, timing/size/duration)

Helper analysis script.

Usage:  python analysis/analyze_v4.py <results.jsonl>
Runs hisup/analyze_v4.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "analyze_v4.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "analyze_v4.py"), run_name="__main__")
