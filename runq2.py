"""Run the Q2 base case and contract sensitivity study."""
import argparse
from pathlib import Path

import gurobipy as gp

from src import experiments_q2
from src.community_models import make_case
from src.data_loader import load_community

RESULTS = Path(__file__).resolve().parent / "results"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "what",
        nargs="?",
        choices=("base", "sweep", "all"),
        default="all",
        help="Which Q2 run to execute (default: all)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Gurobi thread limit (default: Gurobi chooses automatically)",
    )
    args = parser.parse_args()

    if args.threads is not None:
        if args.threads < 0:
            parser.error("--threads must be zero or a positive integer")
        gp.setParam("Threads", args.threads)

    community = load_community("base", day="d1")
    case = make_case(community, name="base_d1")

    if args.what in ("base", "all"):
        experiments_q2.base(
            case, RESULTS / "q2_base_d1", full_milp=True, time_limit=800
        )
    if args.what in ("sweep", "all"):
        experiments_q2.sweep(
            case, RESULTS / "q2_sweep_d1", full_milp=True, time_limit=300
        )