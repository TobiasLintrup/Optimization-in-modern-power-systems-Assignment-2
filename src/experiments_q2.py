"""Run the main Q2 pricing experiment and its contract sensitivity study."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .community_models import Case, CommunityModel, variant
from .pricing_models import PricingModel, best_response_check

STEPS = [
    ("1 cap", {}),
    ("2 +BB", {"bb": "eq"}),
    ("3 +IR(I)", {"bb": "eq", "ir": "I"}),
    ("3 +IR(R)", {"bb": "eq", "ir": "R"}),
    ("fix: soft IR(I)", {"bb": "eq", "ir": "I", "ir_soft": True}),
    ("fix: soft IR(R)", {"bb": "eq", "ir": "R", "ir_soft": True}),
    ("fix: per-member price, IR(I)", {"bb": "eq", "ir": "I", "price": "per_member"}),
    ("fix: per-member price, IR(R)", {"bb": "eq", "ir": "R", "price": "per_member"}),
]


# Solve the three models used as Q2 cost benchmarks.
def solve_benchmarks(case: Case) -> dict:
    return {
        mode: CommunityModel(case, mode).solve()
        for mode in ("R", "I", "C")
    }


# Collect each member's cost under models R, I, and C.
def benchmark_costs(models: dict) -> dict:
    return {
        mode: model.members_table()["total_cost"].to_dict()
        for mode, model in models.items()
    }


# Check whether the posted prices can support C's dispatch and the requested rules.
def solve_variant(
    case: Case,
    options: dict,
    reference_costs: dict,
    dispatch: dict,
    reg: float = 1e-3,
    full_milp: bool = False,
    time_limit: float = 600,
):
    fixed = PricingModel(case, ref_costs=reference_costs, reg=reg, **options)
    fixed.fix_dispatch(dispatch).solve()
    slack_total = sum(fixed.val(value) for value in fixed.slack.values()) if fixed.feasible else 0.0
    no_violation = fixed.feasible and slack_total < 1e-6
    result = fixed if fixed.feasible else None
    info = {
        "feasible_at_C_dispatch": fixed.feasible,
        "method": "price test at C dispatch (optimal)" if no_violation else "price test at C dispatch",
    }
    if full_milp and not no_violation:
        full = PricingModel(case, ref_costs=reference_costs, reg=reg, **options)
        full.solve(time_limit=time_limit, mip_gap=1e-4)
        info["full_milp_status"] = full.status
        if full.feasible and (result is None or full.obj < result.obj - 1e-6):
            result = full
            info["method"] = f"full MILP ({full.status})"
    return result, info


# Run the base case and save its tables as CSV files.
def base(
    case: Case,
    out: Path,
    full_milp: bool = False,
    time_limit: float = 600,
) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    benchmarks = solve_benchmarks(case)
    reference_costs = benchmark_costs(benchmarks)
    community = benchmarks["C"]
    reference = benchmarks["R"]
    dispatch = community.dispatch()
    community_price = community.lam()

    # Check that the prices from C support its dispatch and that members respond optimally.
    price_model = PricingModel(case, ref_costs=reference_costs, fix_x=community_price).solve()
    best_responses = best_response_check(case, price_model)
    indifferent = price_model.indifferent_member_hours()
    checks = price_model.checks()
    validation = pd.DataFrame([
        ("DP cost at lambda(C) = C cost", price_model.obj, community.obj,
         abs(price_model.obj - community.obj) < 1e-4),
        ("largest best-response cost gap", best_responses["cost_gap_DKK"].abs().max(), 0.0,
         best_responses["cost_gap_DKK"].abs().max() < 1e-4),
        ("strong-duality residual", checks["strong_duality_residual_DKK"], 0.0,
         checks["strong_duality_residual_DKK"] < 1e-6),
        ("complementarity residual", checks["complementarity_residual"], 0.0,
         checks["complementarity_residual"] < 1e-6),
        ("duals at the big-M bound", checks["duals_at_bigM"], 0,
         checks["duals_at_bigM"] == 0),
    ], columns=["check", "value", "reference", "pass"])
    validation.to_csv(out / "validation.csv", index=False)
    best_responses.to_csv(out / "best_response_at_lambdaC.csv")
    indifferent.to_csv(out / "indifferent_member_hours_at_lambdaC.csv", index=False)
    print(validation.to_string(index=False), "\n")
    print(f"Indifferent member-hours: {len(indifferent)}")
    print(
        "If members break ties on their own, cap exceedance is "
        f"{best_responses.attrs['exceedance_own_tiebreak_kWh']:.2f} kWh.\n"
    )

    # Solve the required pricing steps at C's dispatch.
    rows = []
    member_tables = {}
    price_tables = {}
    for label, options in STEPS:
        model, info = solve_variant(
            case, options, reference_costs, dispatch,
            full_milp=full_milp, time_limit=time_limit,
        )
        row = {"step": label, **info}
        if model is not None:
            summary = model.summary(C_cost=community.obj, R_cost=reference.obj)
            members = model.members_table()
            member_tables[label] = members
            row.update(summary)
            row["efficiency_cost_vs_C_DKK"] = summary["community_cost_DKK"] - community.obj

            ir_benchmark = options.get("ir", "I")
            for benchmark in ("I", "R"):
                name = f"IR_violation_vs_{benchmark}_DKK"
                row[name] = float(np.maximum(members[f"vs_{benchmark}"], 0).sum())
            row["IR_violation_DKK"] = row[f"IR_violation_vs_{ir_benchmark}_DKK"]
            row["blocking_members"] = (
                ", ".join(members.index[members[f"vs_{ir_benchmark}"] > 1e-4])
                if options.get("ir")
                else ""
            )
            if model.price == "uniform":
                price_tables[label] = model.prices()["x"].to_numpy()
                response = best_response_check(case, model)
                row["max_best_response_gap_DKK"] = float(
                    response["cost_gap_DKK"].abs().max()
                )
            row.update({f"check_{key}": value for key, value in model.checks().items()})
            print(
                f"{label:32s} feasible=True  cost={row['community_cost_DKK']:.2f} "
                f"IR violation={row['IR_violation_DKK']:.2f} "
                f"blocking members=[{row['blocking_members']}]"
            )
        else:
            print(f"{label:32s} feasible=False")
        rows.append(row)

    steps = pd.DataFrame(rows)
    steps.to_csv(out / "steps.csv", index=False)

    # Compare member costs under the pricing steps with their R and I costs.
    community_members = community.members_table()
    costs = pd.DataFrame({
        "archetype": community_members["archetype"],
        "C (dual settlement)": community_members["total_cost"],
    })
    for label, table in member_tables.items():
        costs[label] = table["total_cost"]
    costs["R"] = pd.Series(reference_costs["R"])
    costs["I"] = pd.Series(reference_costs["I"])
    costs.to_csv(out / "member_costs_by_step.csv")
    pd.DataFrame({"lambda_C": community_price, **price_tables}).to_csv(out / "prices.csv")
    return steps


# Test the pricing rules over different cap factors and tariff discounts.
def sweep(
    case: Case,
    out: Path,
    fs=(1.1, 1.2, 1.3, 1.5, 1.75, 2.0),
    betas=(0.25, 0.5, 0.75, 1.0),
    full_milp: bool = False,
    time_limit: float = 600,
) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    tests = [
        ("BB", {"bb": "eq"}),
        ("IR_I", {"bb": "eq", "ir": "I"}),
        ("IR_R", {"bb": "eq", "ir": "R"}),
    ]

    for cap_factor in fs:
        for beta in betas:
            test_case = variant(case, beta=beta, f=cap_factor)
            benchmarks = solve_benchmarks(test_case)
            reference_costs = benchmark_costs(benchmarks)
            community = benchmarks["C"]
            row = {
                "f": cap_factor,
                "beta": beta,
                "C_cost": community.obj,
                "R_cost": benchmarks["R"].obj,
                "I_cost": benchmarks["I"].obj,
                "C_surplus_dual_settlement": community.summary()["budget_surplus_DKK"],
            }

            for label, options in tests:
                model, info = solve_variant(
                    test_case, options, reference_costs, community.dispatch(),
                    full_milp=full_milp, time_limit=time_limit,
                )
                row[f"{label}_feasible"] = model is not None
                row[f"{label}_method"] = info["method"]
                row[f"{label}_milp_status"] = info.get("full_milp_status", "")
                row[f"{label}_efficiency_cost"] = (
                    model.ev(model.grid["community_cost"]) - community.obj
                    if model is not None else np.nan
                )

            # Soft IR finds the smallest violation (at C's dispatch, or freely with full_milp).
            for benchmark in ("I", "R"):
                model, info = solve_variant(
                    test_case,
                    {"bb": "eq", "ir": benchmark, "ir_soft": True},
                    reference_costs,
                    community.dispatch(),
                    full_milp=full_milp, time_limit=time_limit,
                )
                row[f"softIR_{benchmark}_method"] = info["method"]
                row[f"softIR_{benchmark}_milp_status"] = info.get("full_milp_status", "")
                if model is None:
                    row[f"min_IR_violation_{benchmark}"] = np.nan
                    row[f"n_blocking_{benchmark}"] = np.nan
                    row[f"blocking_{benchmark}"] = "BB infeasible"
                    continue
                members = model.members_table()
                blocking = members["IR_slack"] > 1e-4
                row[f"min_IR_violation_{benchmark}"] = float(members["IR_slack"].sum())
                row[f"n_blocking_{benchmark}"] = int(blocking.sum())
                row[f"blocking_{benchmark}"] = ", ".join(members.index[blocking])
                row[f"softIR_{benchmark}_efficiency_cost"] = (
                    model.ev(model.grid["community_cost"]) - community.obj
                )

            rows.append(row)
            print(
                f"f={cap_factor:<5g} beta={beta:<5g} "
                f"BB={row['BB_feasible']} IR(I)={row['IR_I_feasible']} "
                f"IR(R)={row['IR_R_feasible']}"
            )

    results = pd.DataFrame(rows)
    results.to_csv(out / "sweep_contract.csv", index=False)
    return results
