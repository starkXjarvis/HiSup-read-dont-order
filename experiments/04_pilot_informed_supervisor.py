"""04 - Pilot - informed (anticipatory) supervisor, upper bound

Knowing future demand levels cuts seasonal cost by ~59% -> motivates reading text signals.
Output: results/phase1_baselines/pilot_informed_fill95.csv

Usage:  python experiments/04_pilot_informed_supervisor.py 
Runs hisup/pilot_informed.py unchanged (all outputs go to results/)."""
import pathlib, runpy, sys
HISUP = pathlib.Path(__file__).resolve().parents[1] / "hisup"
sys.path.insert(0, str(HISUP)); sys.argv = [str(HISUP / "pilot_informed.py")] + sys.argv[1:]
runpy.run_path(str(HISUP / "pilot_informed.py"), run_name="__main__")
