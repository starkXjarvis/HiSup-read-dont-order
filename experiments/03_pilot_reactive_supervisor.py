"""03 - Pilot - rule-based reactive supervisor (switches alpha on trend/backlog)

Negative result: reacting to past demand adds bullwhip.
Output: results/phase1_baselines/pilot_rule_adaptive_fill95.csv

Usage:  python experiments/03_pilot_reactive_supervisor.py 
Runs hisup/pilot_adaptive.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "pilot_adaptive.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "pilot_adaptive.py"), run_name="__main__")
