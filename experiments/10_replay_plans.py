"""10 - Replay - run saved LLM plans through both executors (no LLM calls)

Needs step 07 (executor parameters).

Usage:  python experiments/10_replay_plans.py results/round5_filter/round5_results.jsonl.gz
Runs hisup/replay_plans.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "replay_plans.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "replay_plans.py"), run_name="__main__")
