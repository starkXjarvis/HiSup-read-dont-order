"""07 - Executor choice - installation POUT vs echelon POUT (Clark-Scarf)

No LLM: shared POS, oracle and simulated imperfect readers on 60 seeds; tunes both executors.
Output: results/executor_compare/exec_compare_<scen>.json (+ per-seed jsonl)

Usage:  python experiments/07_executor_comparison.py hard   (or: s6)
Runs hisup/exec_compare.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "exec_compare.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "exec_compare.py"), run_name="__main__")
