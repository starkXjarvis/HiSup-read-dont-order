"""15 - Same-parameter, order-cap, equivalence and rule-reader analyses

CPU only. Output: revision_cpu.json
Usage:  python experiments/15_revision_cpu.py 
Runs hisup/revision_cpu.py unchanged (all outputs go to results/revision/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "revision_cpu.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "revision_cpu.py"), run_name="__main__")
