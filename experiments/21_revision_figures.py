"""21 - Figures of the revised manuscript

Output: Fig2/Fig3 (pdf, png)
Usage:  python experiments/21_revision_figures.py [output dir]
Runs hisup/revision_figures.py unchanged (all outputs go to results/revision/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "revision_figures.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "revision_figures.py"), run_name="__main__")
