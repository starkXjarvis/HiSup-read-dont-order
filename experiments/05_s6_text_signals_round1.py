"""05 - Round 1 - scenario S6 (templated text), HiSup-Direct / HiSup-Extract v1-v2

CPU methods: tune / eval / summary.  LLM methods need a running Ollama server (qwen3:4b).
Output: results/s6_text_signals/

Usage:  python experiments/05_s6_text_signals_round1.py tune | eval [--llm extract|direct] | summary
Runs hisup/run_s6.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "run_s6.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "run_s6.py"), run_name="__main__")
