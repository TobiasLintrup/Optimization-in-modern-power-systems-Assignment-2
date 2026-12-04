"""Q1 figures, drawn from the CSV files written by runq1.py (no model is solved here).

    python plotsq1.py

Saves to results/q1_figures/ (PNG and PDF(commented out)):
  q1_fig1_hourly_base      base case hour by hour: import against the cap (R, sum I, C), and C's
                           internal price against the day-ahead and discounted grid prices
  q1_fig2_contract_terms   contract sensitivity: community gain against R over the cap factor f for
                           every discount beta (C and sum I), and the import above the cap the DSO sees
  q1_fig3_settlement       dual settlement of C per member: gain against R and against I, under
                           scheme A (dual prices) and scheme B (congestion rent returned by kappa_i)

Every figure stacks its panels on a shared x-axis. Model colours are the same in every figure.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import load_community

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BASE = RESULTS / "q1_base_d1"
SWEEP = RESULTS / "q1_sweep_d1"
OUT = ROOT / "figures" / "q1"

COLOR = {"R": "#7f7f7f", "I": "#1f77b4", "C": "#d62728"}
LABEL = {
    "R": r"$\mathcal{R}$ (no contract)",
    "I": r"$\Sigma_i\,\mathcal{I}_i$ (individual)",
    "C": r"$\mathcal{C}$ (community)",
}
SCHEME = {"A": ("#fcae91", "A: dual prices"), "B": ("#a50f15", r"B: rent returned by $\kappa_i$")}


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    # fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT / name}.png")


# Figure 1: what the contract does to the import profile, and the price that does it.
def fig_hourly(community) -> None:
    contract = community.contract
    imports = pd.read_csv(BASE / "import_profiles.csv", index_col="hour")
    hourly = pd.read_csv(BASE / "hourly_C.csv", index_col="hour")
    beta = float(contract.tariff_discount_ratio)
    hours = hourly.index.to_numpy()
    p = hourly["price_DA"].to_numpy()
    p_imp = p + (1 - beta) * float(community.import_tariff)
    p_exp = p - (1 - beta) * float(community.export_tariff)
    binding = hourly["cap_rent"].to_numpy() > 1e-6

    fig, (ax_q, ax_p) = plt.subplots(2, 1, figsize=(6.8, 6.0), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 2]})
    for ax in (ax_q, ax_p):
        for t in hours[binding]:
            ax.axvspan(t - 0.5, t + 0.5, color="#fde0dd", lw=0, zorder=0)
        ax.grid(alpha=0.3)

    for model in ("R", "I", "C"):
        ax_q.step(hours, imports[model], where="mid", color=COLOR[model], label=LABEL[model],
                  lw=2.2 if model == "C" else 1.6)
    ax_q.step(hours, hourly["cap"], where="mid", color="k", ls="--", lw=1.2, label=r"cap $\bar P^{DSO}$")
    ax_q.set_ylabel("Community import (kW)")
    ax_q.set_title("Base case: the community contract flattens the import onto the cap")
    ax_q.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")

    ax_p.step(hours, p, where="mid", color="0.4", lw=1.2, label=r"day-ahead $p_t$")
    ax_p.step(hours, p_imp, where="mid", color="0.4", ls=":", lw=1.2, label=r"$p'^{imp}_t$, $p'^{exp}_t$")
    ax_p.step(hours, p_exp, where="mid", color="0.4", ls=":", lw=1.2)
    ax_p.step(hours, hourly["lambda"], where="mid", color=COLOR["C"], lw=2.0,
              label=r"internal price $\lambda_t$ of $\mathcal{C}$")
    ax_p.set_ylabel("Price (DKK/kWh)")
    ax_p.set_xlabel("Hour of the day (shaded: cap binding in $\\mathcal{C}$)")
    ax_p.set_xticks(range(0, 24, 2))
    ax_p.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    print("Hours with the cap binding in C:", int(binding.sum()))
    print(f"Highest internal price: {hourly['lambda'].max():.2f} DKK/kWh "
          f"at hour {int(hourly['lambda'].idxmax())}")
    save(fig, "q1_fig1_hourly_base")


# Figure 2: when the contract is worth signing (community) and what the DSO gets.
def fig_contract_terms(contract) -> None:
    sweep = pd.read_csv(SWEEP / "sweep_contract.csv")
    grid = sweep[sweep["sweep"] == "grid"]
    base_f = float(contract.capacity_limit_daily_energy_factor)
    base_beta = float(contract.tariff_discount_ratio)
    betas = np.sort(grid["beta"].unique())
    shades = {"C": plt.cm.Reds(np.linspace(0.45, 0.95, len(betas))),
              "I": plt.cm.Blues(np.linspace(0.45, 0.95, len(betas)))}

    fig, (ax_gain, ax_exc) = plt.subplots(2, 1, figsize=(6.8, 6.4), sharex=True)
    r_cost = grid[grid["model"] == "R"].groupby("f")["community_cost_DKK"].first()
    for model, style in (("C", "-"), ("I", "--")):
        for shade, beta in zip(shades[model], betas):
            rows = grid[(grid["model"] == model) & np.isclose(grid["beta"], beta)].sort_values("f")
            gain = r_cost.loc[rows["f"]].to_numpy() - rows["community_cost_DKK"].to_numpy()
            ax_gain.plot(rows["f"], gain, style, color=shade, marker="o" if model == "C" else "s", ms=4,
                         lw=2.2 if np.isclose(beta, base_beta) else 1.3,
                         label=rf"{LABEL[model].split(' (')[0]}, $\beta={beta:g}$")
    ax_gain.axhline(0, color="k", lw=1)
    edge = ax_gain.get_yaxis_transform()  # x in axes units, y in data units
    ax_gain.text(1.01, 3, "worth\nsigning \u2191", transform=edge, va="bottom", ha="left", fontsize=8)
    ax_gain.text(1.01, -3, "not worth\nsigning \u2193", transform=edge, va="top", ha="left", fontsize=8)
    ax_gain.set_ylabel(r"Community gain vs $\mathcal{R}$ (DKK/day)")
    ax_gain.set_title(rf"Contract terms ($\alpha^{{DSO}}={grid['alpha'].iloc[0]:g}$): "
                      "the community pays off far earlier than individual contracts")
    ax_gain.legend(frameon=False, fontsize=7, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.08))

    # Import above the community cap (kWh/day). It does not depend on beta in this sweep,
    # so it is drawn once, at the base discount; the check below says so if that changes.
    spread = grid.groupby(["model", "f"])["exceedance_kWh"].agg(lambda x: x.max() - x.min()).max()
    if spread > 1e-3:
        print(f"Warning: the excess import varies with beta by up to {spread:.3f} kWh; "
              "the lower panel shows the base discount only.")
    for model in ("R", "I", "C"):
        rows = grid[(grid["model"] == model) & np.isclose(grid["beta"], base_beta)].sort_values("f")
        ax_exc.plot(rows["f"], rows["exceedance_kWh"], color=COLOR[model], marker="o", ms=4, label=LABEL[model])
    ax_exc.set_ylabel("Import above the cap (kWh/day)")
    ax_exc.set_xlabel(r"Cap factor $f$ (cap energy / import without contract)")
    ax_exc.legend(frameon=False, fontsize=8, loc="upper right")

    for ax in (ax_gain, ax_exc):
        ax.axvline(base_f, color="0.8", lw=1, zorder=0)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "q1_fig2_contract_terms")


# Figure 3: who gains inside the community under the dual settlement.
def fig_settlement() -> None:
    table = pd.read_csv(BASE / "settlement_C.csv", index_col="member")
    members = table.index.to_list()  # already ordered by slope, then asset class
    x = np.arange(len(members))
    width = 0.38

    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.8), sharex=True)
    for ax, bench in zip(axes, ("R", "I")):
        for offset, scheme in ((-width / 2, "A"), (width / 2, "B")):
            cost = table["total_cost"] if scheme == "A" else table["total_cost_B"]
            gain = table[f"cost_{bench}"] - cost
            ax.bar(x + offset, gain, width, color=SCHEME[scheme][0], label=SCHEME[scheme][1])
        ax.axhline(0, color="k", lw=1)
        ax.set_ylabel(rf"Gain vs $\mathcal{{{bench}}}$ (DKK/day)")
        ax.grid(axis="y", alpha=0.3)
        for boundary in range(4, len(members), 4):
            ax.axvline(boundary - 0.5, color="0.6", lw=0.8)
    for group, slope in enumerate(("0.25", "0.5", "1.0", "2.0")):
        axes[0].text(4 * group + 1.5, axes[0].get_ylim()[1], rf"$c^L={slope}$", ha="center", va="top", fontsize=8)
    axes[0].set_title("Settlement of $\\mathcal{C}$: below zero = member worse off than its benchmark")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(members, rotation=60, ha="right", fontsize=8)
    fig.tight_layout()
    save(fig, "q1_fig3_settlement")


if __name__ == "__main__":
    base = load_community("base", day="d1")
    fig_hourly(base)
    fig_contract_terms(base.contract)
    fig_settlement()