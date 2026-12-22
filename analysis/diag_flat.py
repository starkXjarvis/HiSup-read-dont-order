"""analysis - Flat-agent prompt dump / sanity check

Helper analysis script.

Usage:  python analysis/diag_flat.py <results.jsonl>
Runs hisup/diag_flat.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "diag_flat.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "diag_flat.py"), run_name="__main__")
