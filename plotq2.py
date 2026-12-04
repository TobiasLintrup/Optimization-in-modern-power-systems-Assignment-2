"""Plot the Question 2 base-case results (posted prices, member costs, cost of each requirement).

Reads results/q2_base_d1 and results/q2_sweep_d1 (written by runq2.py) and results/q1_base_d1/hourly_C.csv
(day-ahead prices). Figures are saved to figures/q2/ as PNG (300 dpi) and PDF (commented out).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

Q2 = Path("results/q2_base_d1")
Q1 = Path("results/q1_base_d1")
OUT = Path("figures/q2")
OUT.mkdir(parents=True, exist_ok=True)

BETA, TAU_IMP = 0.75, 0.5  # base contract (data/dso_contract_params.json, data/bus_params.json)
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#666666"
INK, GRID = "#191919", "#e3e3e3"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8.5,
    "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    # fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


def ext(x):
    x = np.asarray(x)
    return np.append(x, x[-1])


# ---------------------------------------------------------------- Figure 1: prices
def fig_prices():
    prices = pd.read_csv(Q2 / "prices.csv", index_col=0)
    da = pd.read_csv(Q1 / "hourly_C.csv", index_col="hour")["price_DA"]
    p_imp = da + (1 - BETA) * TAU_IMP  # discounted import price: the manager's marginal cost of an extra kWh
    panels = [
        ("1 cap", "Cap only", BLUE),
        ("2 +BB", "Cap + budget balance", ORANGE),
        ("3 +IR(I)", "Cap + budget balance + IR vs I (hard)", AQUA),
        ("fix: soft IR(R)", "Cap + budget balance + soft IR vs R", AQUA),
    ]
    hours = np.arange(25)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
    for ax, (col, title, colour) in zip(axes.ravel(), panels):
        ax.step(hours, ext(prices["lambda_C"]), where="post", color=GREY, lw=1.4, ls="--",
                label=r"Dual price $\lambda_t$ of $\mathcal{C}$")
        ax.step(hours, ext(p_imp), where="post", color=GREY, lw=1.0, ls=":",
                label="Discounted import price")
        ax.step(hours, ext(prices[col]), where="post", color=colour, lw=2.2, label=r"Posted price $x_t$")
        ax.set_title(title)
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 4))
        ax.set_ylim(0, 17)
    for ax in axes[1]:
        ax.set_xlabel("Hour of day")
    for ax in axes[:, 0]:
        ax.set_ylabel("Price (DKK/kWh)")
    h, l = axes[0, 0].get_legend_handles_labels()
    axes[0, 1].annotate("hour 19: 15.9", xy=(19.2, prices.loc[19, "2 +BB"] - 0.3), xytext=(11.5, 14.5),
                        arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8), color=GREY, fontsize=8.5)
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Posted internal prices as the requirements are added (uniform price, day d1)", y=1.09, fontsize=10)
    fig.tight_layout()
    save(fig, "q2_fig1_prices")


# ---------------------------------------------------------------- Figure 2: member costs
def fig_members():
    c = pd.read_csv(Q2 / "member_costs_by_step.csv", index_col=0)
    assets = {"": 0, "+PV": 1, "+BAT": 2, "+PV+BAT": 3}

    def key(a):
        slope, _, asset = a.partition("+")
        return (assets["+" + asset if asset else ""], slope)

    c = c.loc[sorted(c.index, key=lambda m: key(c.loc[m, "archetype"]))]
    cols = [
        ("C (dual settlement)", r"$\mathcal{C}$ duals"),
        ("1 cap", "Cap only"),
        ("2 +BB", "+ BB"),
        ("3 +IR(I)", "+ IR(I)\n(hard)"),
        ("fix: soft IR(R)", "+ IR(R)\n(soft)"),
        ("fix: per-member price, IR(I)", "Per-mem.\nIR(I)"),
        ("fix: per-member price, IR(R)", "Per-mem.\nIR(R)"),
    ]
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#f4f4f4", ORANGE])
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True)
    for ax, ref, title in zip(axes, ["R", "I"], ["vs no contract (R)", "vs individual contracts (I)"]):
        data = np.column_stack([c[k] - c[ref] for k, _ in cols])
        lim = max(abs(data).max(), 1)
        im = ax.imshow(data, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([n for _, n in cols], fontsize=8)
        ax.set_yticks(range(len(c)))
        ax.set_yticklabels(c["archetype"])
        ax.grid(False)
        ax.set_title(f"Member cost change {title}")
        for (i, j), v in np.ndenumerate(data):
            ax.text(j, i, f"{v + 0.0:.1f}" if abs(v) >= 0.05 else "0.0", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.65 * lim else INK)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02,
                 label="DKK/day  (blue: member better off, orange: worse off)")
    save(fig, "q2_fig2_member_costs")


# ---------------------------------------------------------------- Figure 3: cost of each requirement
def fig_steps():
    s = pd.read_csv(Q2 / "steps.csv").set_index("step")
    rows = [
        ("1 cap", "Cap only", False),
        ("2 +BB", "+ BB", False),
        ("3 +IR(I)", "+ IR(I)\n(hard)*", True),
        ("fix: soft IR(R)", "+ IR(R)\n(soft)*", True),
        ("fix: per-member price, IR(I)", "Per-mem.\nIR(I)", False),
        ("fix: per-member price, IR(R)", "Per-mem.\nIR(R)", False),
    ]
    x = np.arange(len(rows))
    labels = [r[1] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))

    # Panel 1: efficiency cost against C.
    ax = axes[0]
    v = [s.loc[k, "efficiency_cost_vs_C_DKK"] for k, _, _ in rows]
    bars = ax.bar(x, np.maximum(v, 0), 0.6, color=BLUE)
    for b, (_, _, unconverged) in zip(bars, rows):
        if unconverged:
            b.set_hatch("///")
            b.set_edgecolor("white")
    ax.set_ylabel(r"Community cost minus $\mathcal{C}$ (DKK)")
    ax.set_title("Efficiency cost of the requirement")
    for xi, vi in zip(x, v):
        ax.text(xi, max(vi, 0) + 0.2, f"{vi:.2f}" if abs(vi) >= 0.005 else "0", ha="center", fontsize=8)

    # Panel 2: manager budget.
    ax = axes[1]
    v = [s.loc[k, "budget_surplus_DKK"] for k, _, _ in rows]
    ax.bar(x, v, 0.6, color=ORANGE)
    ax.set_ylabel("Payments collected minus manager cost (DKK)")
    ax.set_title("Manager's budget surplus")
    for xi, vi in zip(x, v):
        ax.text(xi, vi + 3, f"{vi:.1f}" if abs(vi) >= 0.05 else "0", ha="center", fontsize=8)

    # Panel 3: members worse off.
    ax = axes[2]
    w = 0.38
    ax.bar(x - w / 2, [s.loc[k, "worse_than_R"] for k, _, _ in rows], w - 0.04, color=BLUE, label="worse off than in R")
    ax.bar(x + w / 2, [s.loc[k, "worse_than_I"] for k, _, _ in rows], w - 0.04, color=ORANGE, label="worse off than in I")
    ax.set_ylabel("Members (of 16)")
    ax.set_title("Individual rationality violations")
    ax.set_ylim(0, 16)
    ax.legend(loc="upper right")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.grid(axis="x", visible=False)
    fig.text(0.01, -0.06,
             "* Full MILP stopped at the 600 s limit: the hard IR(I) cost is an incumbent, and the soft IR(R) cost has a MIP gap of "
             f"{s.loc['fix: soft IR(R)', 'mip_gap']:.0%}, so treat it as an upper bound. "
             "Hard IR(R) found no solution within the limit and is omitted.",
             fontsize=8, color=GREY, wrap=True)
    fig.tight_layout()
    save(fig, "q2_fig3_requirement_costs")


# ---------------------------------------------------------------- Sensitivity study (f x beta)
SWEEP = Path("results/q2_sweep_d1/sweep_contract.csv")
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", ["#f4f4f4", BLUE])
SEQ_ORANGE = LinearSegmentedColormap.from_list("seq_orange", ["#f4f4f4", ORANGE])


def cell_status(row, prefix, value_col, hard=True):
    """Return (value, label_suffix, kind): kind is value / infeasible / unknown."""
    status = row.get(f"{prefix}_milp_status")
    value = row[value_col]
    if hard and not row[f"{prefix}_feasible"]:
        return np.nan, "", ("infeasible" if status == "infeasible" else "unknown")
    return value, ("†" if status == "time_limit" else ""), "value"


def heatmap(ax, df, getter, cmap, vmax, fmt, title, extra=None, font_scale=1.0):
    fs = sorted(df["f"].unique())
    betas = sorted(df["beta"].unique())
    grid = np.full((len(fs), len(betas)), np.nan)
    for i, f in enumerate(fs):
        for j, b in enumerate(betas):
            row = df[(df["f"] == f) & (df["beta"] == b)].iloc[0]
            value, suffix, kind = getter(row)
            if kind == "value":
                grid[i, j] = max(value, 0.0) if abs(value) < 5e-3 else value
            text, color = None, INK
            if kind == "value":
                text = (fmt(value) if value >= 5e-3 else "0") + suffix
                if extra is not None:
                    text += extra(row)
            elif kind == "infeasible":
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="#d9d9d9", ec="white", lw=1))
                text = "infeasible"
            else:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="white", ec=GREY, lw=0.6, hatch="////"))
                text = "no solution\nfound"
            ax.text(j, i, text, ha="center", va="center",
                    fontsize=(7.5 if kind != "value" else 8.5) * font_scale, color=color,
                    bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.8) if kind == "unknown" else None)
    im = ax.imshow(np.ma.masked_invalid(grid), origin="lower", cmap=cmap, norm=Normalize(0, vmax), aspect="auto")
    ax.set_xticks(range(len(betas)))
    ax.set_xticklabels([f"{b:g}" for b in betas], fontsize=9 * font_scale)
    ax.set_yticks(range(len(fs)))
    ax.set_yticklabels([f"{f:g}" for f in fs], fontsize=9 * font_scale)
    ax.set_xlabel(r"Tariff discount $\beta$", fontsize=9 * font_scale)
    ax.set_title(title, fontsize=10 * font_scale)
    ax.grid(False, which="major")
    ax.set_xticks(np.arange(-.5, len(betas), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(fs), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def fig_efficiency(df):
    """Efficiency cost (community cost minus C) of each requirement."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    specs = [
        ("BB", "Budget balance"),
        ("IR_I", "Budget balance + IR vs I"),
        ("IR_R", "Budget balance + IR vs R"),
    ]
    for ax, (prefix, title) in zip(axes, specs):
        def getter(row, p=prefix):
            if p == "BB":
                status = row.get("BB_milp_status")
                return row["BB_efficiency_cost"], ("†" if status == "time_limit" else ""), "value"
            return cell_status(row, p, f"{p}_efficiency_cost")
        im = heatmap(ax, df, getter, SEQ_BLUE, 10, lambda v: f"{v:.2f}" if v < 10 else f"{v:.1f}", title)
    axes[0].set_ylabel("Cap factor $f$")
    fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02, extend="max",
                 label=r"Community cost minus $\mathcal{C}$ (DKK/day), colour capped at 10")
    fig.suptitle("What each requirement costs the community when one uniform price must meet it", y=1.02, fontsize=10)
    fig.text(0.01, -0.07,
             "† MILP stopped at its time limit: the value is the best solution found (an upper bound on the cost). "
             "Grey: proven infeasible. Hatched: no solution found in the time limit (unknown, not infeasible). "
             "Cells without a mark are optimal.",
             fontsize=8, color=GREY, wrap=True)
    save(fig, "q2_fig4_sweep_efficiency_cost")


def fig_violation(df):
    """Smallest IR violation when IR is soft, with the number of blocking members."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    for ax, (b, title, vmax, cmap) in zip(axes, [("I", "Smallest IR violation vs I (DKK/day)", 17, SEQ_ORANGE),
                                                  ("R", "Smallest IR violation vs R (DKK/day)", 115, SEQ_ORANGE)]):
        def getter(row, b=b):
            return (max(row[f"min_IR_violation_{b}"], 0.0),
                    "†" if row[f"softIR_{b}_milp_status"] == "time_limit" else "", "value")
        im = heatmap(ax, df, getter, cmap, vmax, lambda v: f"{v:.1f}", title,
                     extra=lambda row, b=b: f"\n({int(row[f'n_blocking_{b}'])} blocking)",
                     font_scale=0.8)
        cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
        cbar.ax.tick_params(labelsize=7.5)
    axes[0].set_ylabel("Cap factor $f$", fontsize=8)
    fig.suptitle("When a uniform price cannot satisfy IR: how much violation remains, and how many members block",
                 y=1.02, fontsize=9)
    fig.text(0.01, -0.06,
             "Budget balance imposed, IR soft (violation minimised). † MILP stopped at its time limit: the violation is an upper bound on the minimum.",
             fontsize=7.5, color=GREY)
    save(fig, "q2_fig5_sweep_ir_violation")


if __name__ == "__main__":
    fig_prices()
    fig_members()
    fig_steps()
    sweep = pd.read_csv(SWEEP)
    fig_efficiency(sweep)
    fig_violation(sweep)
