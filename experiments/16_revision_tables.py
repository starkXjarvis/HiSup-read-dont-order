"""16 - Reader tables in the fixed and tuned views (revised protocol)

Replays all LLM traces + rule-based reader on S6-hard and S6-para. Output: table_readers.{json,md}
Usage:  python experiments/16_revision_tables.py results/final/final_results.jsonl.gz results/revision/v7_hard.jsonl.gz results/revision/v7_para.jsonl.gz
Runs hisup/revision_tables.py unchanged (all outputs go to results/revision/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "revision_tables.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "revision_tables.py"), run_name="__main__")
