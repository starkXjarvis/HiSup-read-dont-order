"""06 - Rounds 2-5 and the final run - all LLM methods on S6 / S6-hard

Baselines (CPU): eval --scen hard.  Readers: --llm extract3|vote|voten|fvote; flat agents: --llm flat --pv 1|2|3;
OR->LLM: --llm orllm.  Seeds via --seeds 100-159, temperature via --temp, repeats via --repeat.
Output: results/s6_hard_messages/results.jsonl (one line per method x seed, with traces).

Usage:  python experiments/06_llm_experiments.py eval --scen hard --llm vote --model qwen3:4b --temp 0.7 --seeds 100-159
Runs hisup/run_exp.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "run_exp.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "run_exp.py"), run_name="__main__")
