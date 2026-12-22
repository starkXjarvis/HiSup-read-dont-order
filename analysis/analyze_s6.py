"""analysis - Round-1 S6 summary and paired tests

Helper analysis script.

Usage:  python analysis/analyze_s6.py <results.jsonl>
Runs hisup/analyze_s6.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "analyze_s6.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "analyze_s6.py"), run_name="__main__")
