"""analysis - Round-2 S6-hard message-accuracy and cost tables

Helper analysis script.

Usage:  python analysis/analyze_round2.py <results.jsonl>
Runs hisup/analyze_round2.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "analyze_round2.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "analyze_round2.py"), run_name="__main__")
