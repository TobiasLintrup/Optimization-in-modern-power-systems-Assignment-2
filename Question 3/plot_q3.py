"""Plot holdout community costs and daily cap breaches from a completed Q3 study."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from q3_expected import result_path


def read_study(relative, quick):
    directory = result_path(relative)
    metadata = json.loads((directory / "scenarios.json").read_text(encoding="utf-8"))
    if not metadata["complete"] or metadata["options"]["quick"] != quick:
        raise ValueError(f"Expected a completed study at {relative}")
    return (
        metadata,
        pd.read_csv(directory / "summary.csv"),
        pd.read_csv(directory / "scenario_results.csv"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Plot the reduced validation runs.")
    args = parser.parse_args()
    folder = Path("quick" if args.quick else "full")
    suffix = "" if args.quick else "_best"
    expected, cvar, chance = [
        read_study(folder / directory, args.quick)
        for directory in (f"expected_soft{suffix}", f"cvar_soft{suffix}",
                          "chance_soft_guide" if args.quick else "chance_soft_best")
    ]
    baseline = expected[0]
    keys = ("input_sha256", "members", "cap_kW", "training_seed", "training", "test_seed", "test")
    if any(baseline[key] != study[0][key] for study in (cvar, chance) for key in keys):
        raise ValueError("The study inputs or scenario pools differ.")
    if any(study[0]["options"]["reference"] != baseline["options"]["reference"]
           for study in (cvar, chance)):
        raise ValueError("The participation benchmarks differ between studies.")

    expected_rows = expected[1][expected[1]["policy"].str.startswith("E_n")].sort_values("n")
    cvar_rows = cvar[1].sort_values(["n", "risk_weight"])
    chance_rows = chance[1][~chance[1]["policy"].str.endswith("_guided")].copy()
    chance_rows = chance_rows[chance_rows["n"] == chance_rows["n"].max()].sort_values("epsilon")
    closest = (chance_rows["epsilon"] - 0.2).abs().idxmin()
    chosen = chance_rows.loc[closest]
    curves = [
        (expected[2], "DP", "Deterministic DP", "#575757", "--"),
        (expected[2], expected_rows.iloc[-1]["policy"], "SDP-E", "#17466d", "-"),
        (cvar[2], cvar_rows.iloc[-1]["policy"], "SDP-CVaR", "#705187", ":"),
        (chance[2], chosen["policy"], f"SDP-CC at {chosen['epsilon']:.0%}", "#a44514", "-."),
    ]
    guides = chance[1][(chance[1]["status"] == "training_feasible") &
                       (chance[1]["n"] == chosen["n"])]
    if not guides.empty:
        guide = guides.loc[(guides["epsilon"] - chosen["epsilon"]).abs().idxmin()]
        curves.append((chance[2], guide["policy"], f"{guide['epsilon']:.0%} schedule guide",
                       "#287861", "--"))
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    figure, (cost_axis, chance_axis) = plt.subplots(1, 2, figsize=(8.6, 4.3), layout="constrained")
    if args.quick:
        figure.suptitle("Quick validation - 2 members and 3 holdout days")
    count = len(baseline["test"])
    for rows, policy, label, color, style in curves:
        sample = rows[(rows["policy"] == policy) & (rows["sample"] == "test")]
        if sample.empty:
            continue
        if sorted(sample["scenario"].astype(int)) != sorted(draw["id"] for draw in baseline["test"]):
            raise ValueError(f"Wrong holdout scenario IDs for {policy}")
        costs = np.sort(sample["cost_DKK"].to_numpy())
        cost_axis.step(np.r_[costs[0], costs], np.arange(count + 1) / count, where="post",
                       label=label, color=color, linestyle=style, linewidth=1.6)
    if cost_axis.lines:
        cost_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    else:
        cost_axis.text(0.5, 0.5, "No holdout policies available", ha="center",
                       transform=cost_axis.transAxes)
    cost_axis.set(xlabel="Holdout community cost (DKK)", ylabel="Share of days at or below cost",
                  ylim=(0, 1.03))

    groups = np.arange(len(chance_rows))
    for offset, sample, label, color in [
        (-0.23, "fit", "Optimized training", "#17466d"),
        (0.0, "train_replay", "Independent training", "#6f8da7"),
        (0.23, "test", "Independent holdout", "#a44514"),
    ]:
        key = f"{sample}_cap_breach_rate"
        if key in chance_rows:
            chance_axis.bar(groups + offset, chance_rows[key] * 100, width=0.22,
                            label=label, color=color, zorder=2)
    chance_axis.scatter(groups, chance_rows["epsilon"] * 100, marker="_", s=180,
                        linewidths=2, color="#242424", label="Training target", zorder=3)
    chance_axis.set(xticks=groups, xticklabels=[f"{target:.0%}" for target in chance_rows["epsilon"]],
                    xlabel="SDP-CC violation target", ylabel="Days with a cap breach (%)",
                    ylim=(0, 131), yticks=np.arange(0, 101, 25))
    chance_axis.legend(loc="upper center", ncol=2, frameon=False, fontsize=8)
    for axis in (cost_axis, chance_axis):
        axis.grid(axis="y", color="#dedede", linewidth=0.6)
        axis.set_axisbelow(True)

    output = result_path(folder / "q3_holdout.pdf")
    figure.savefig(output, metadata={"Title": "Question 3 holdout costs and daily cap breaches"})
    plt.close(figure)
    print(f"Figure saved to {output}")


if __name__ == "__main__":
    main()
