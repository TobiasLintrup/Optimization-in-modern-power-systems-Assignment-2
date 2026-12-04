"""Run the Question 3 pricing experiments."""

import argparse
from pathlib import Path

from src import experiments_q3


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run the smaller validation studies.")
    parser.add_argument("--no-time-limit", action="store_true", help="Disable Q3 solver time limits.")
    parser.add_argument("--threads", type=int, help="Override the number of Gurobi threads for Q3 pricing solves.")
    parser.add_argument(
        "--experiment", choices=("all", *experiments_q3.EXPERIMENTS, "plot"), default="all",
        help="Run one experiment, regenerate the combined plot, or run the full suite.",
    )
    parser.add_argument(
        "--q2-prices", type=Path,
        help="Optional existing Q2 base-case prices.csv for the full expected-cost study.",
    )
    args = parser.parse_args()
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be a positive integer.")
    if args.quick and args.experiment in ("strict-best", "strict-i"):
        parser.error("The strict settlement studies use the full community.")
    if args.q2_prices is not None and (args.quick or args.experiment not in ("all", "expected")):
        parser.error("--q2-prices applies to the full expected-cost study.")
    experiments_q3.run(args.experiment, quick=args.quick, q2_prices=args.q2_prices,
                       no_time_limit=args.no_time_limit, threads=args.threads)
