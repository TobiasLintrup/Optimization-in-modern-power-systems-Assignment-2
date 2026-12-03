"""Run the Q2 base case and contract sensitivity study."""
import sys
from pathlib import Path

from src import experiments_q2
from src.community_models import make_case
from src.data_loader import load_community

RESULTS = Path(__file__).resolve().parent / "results"


if __name__ == "__main__":
    community = load_community("base", day="d1")
    case = make_case(community, name="base_d1")
    what = sys.argv[1] if len(sys.argv) > 1 else "all"

    if what in ("base", "all"):
        experiments_q2.base(case, RESULTS / "q2_base_d1", full_milp=True, time_limit=600)
    if what in ("sweep", "all"):
        experiments_q2.sweep(case, RESULTS / "q2_sweep_d1", full_milp=True, time_limit=120)