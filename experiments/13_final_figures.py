"""13 - Paper figures - Figure 1 (reading gain by reader/executor), Figure 2 (sensitivity)

Needs steps 08 and 11.  Output: results/final/fig_main.{png,pdf}, fig_sensitivity.{png,pdf}

Usage:  python experiments/13_final_figures.py 
Runs hisup/final_figures.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "final_figures.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "final_figures.py"), run_name="__main__")
