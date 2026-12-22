"""17 - TOST equivalence, pairwise tests, largest orders

Output: revision_extra.json
Usage:  python experiments/17_revision_extra.py results/final/final_results.jsonl.gz results/revision/v7_hard.jsonl.gz results/revision/v7_para.jsonl.gz
Runs hisup/revision_extra.py unchanged (all outputs go to results/revision/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "revision_extra.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "revision_extra.py"), run_name="__main__")
