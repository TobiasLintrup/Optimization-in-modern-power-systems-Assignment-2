"""Launch the existing Q3 experiments with a temporary in-memory time limit."""

from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import re
import sys


MAIN_SOLVE_SECONDS = 2520
REQUESTED_THREADS = 8
GUROBI_VERSION = "13.0.1"
REPOSITORY = Path(__file__).resolve().parent


def environment():
    """Report the selected environment without opening a Gurobi licence."""
    package_names = ("gurobipy", "numpy", "pandas", "matplotlib")
    try:
        packages = {name: version(name) for name in package_names}
    except PackageNotFoundError as error:
        raise ValueError(f"{error}. Install the documented Question 3 environment.") from error
    if packages["gurobipy"] != GUROBI_VERSION:
        raise ValueError(
            f"Selected Python has gurobipy {packages['gurobipy']}. "
            f"Select the documented Gurobi {GUROBI_VERSION} environment with -PythonExe."
        )
    config_path = REPOSITORY / "data" / "q3_scenarios.json"
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    return {
        "python_version": platform.python_version(),
        "packages": packages,
        "configuration_file": config_path.relative_to(REPOSITORY).as_posix(),
        "configuration_sha256": sha256(config_bytes).hexdigest(),
        "training_seed": config["training_seed"],
        "test_seed": config["test_seed"],
    }


def run(output):
    """Reuse the normal experiment entry point and keep the original JSON intact."""
    from src import experiments_q3 as q3

    load_json = q3.sg.load_json

    def load_with_budget(name, *args, **kwargs):
        data = load_json(name, *args, **kwargs)
        if name == "q3_scenarios.json":
            for settings in data["experiments"].values():
                settings["time_limit"] = MAIN_SOLVE_SECONDS
        return data

    q3.RESULTS = output
    q3.sg.load_json = load_with_budget
    try:
        print(f"Results: {output / 'full'}", flush=True)
        q3.run("all", threads=REQUESTED_THREADS)
    finally:
        q3.sg.load_json = load_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-environment", action="store_true")
    mode.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if Path.cwd().resolve() != REPOSITORY or not (REPOSITORY / "src/experiments_q3.py").is_file():
        parser.error("Use the repository directory containing src/experiments_q3.py.")
    try:
        facts = environment()
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if args.check_environment:
        print(json.dumps(facts))
        return
    output = args.run_dir.resolve()
    if (
        output.parent != (REPOSITORY / "results").resolve()
        or not re.fullmatch(r"q3_10h_\d{8}_\d{6}", output.name)
        or not output.is_dir()
        or (output / "full").exists()
    ):
        parser.error("Use a fresh timestamped results directory allocated by run_q3_full.ps1.")
    run(output)


if __name__ == "__main__":
    main()
