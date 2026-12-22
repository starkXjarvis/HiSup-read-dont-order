"""18 - Per-echelon agent bullwhip from repeated runs

Output: agent_bullwhip.json
Usage:  python experiments/18_agent_bullwhip.py results/final/final_results.jsonl.gz results/final/final_results_B.jsonl.gz results/revision/v7_hard.jsonl.gz
Runs hisup/agent_bullwhip.py unchanged (all outputs go to results/revision/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "agent_bullwhip.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "agent_bullwhip.py"), run_name="__main__")
