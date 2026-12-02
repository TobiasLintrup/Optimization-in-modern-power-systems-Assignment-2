"""Run the Q2 base case and contract sensitivity study."""
from pathlib import Path

from src import experiments_q2
from src.community_models import make_case
from src.data_loader import load_community

RESULTS = Path(__file__).resolve().parent / "results"


if __name__ == "__main__":
    community = load_community("base", day="d1")
    case = make_case(community, name="base_d1")

    # Save the base case and sensitivity results in separate folders.
    experiments_q2.base(case, RESULTS / "q2_base_d1")
    experiments_q2.sweep(case, RESULTS / "q2_sweep_d1")
