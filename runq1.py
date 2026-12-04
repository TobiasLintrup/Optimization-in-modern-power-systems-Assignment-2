"""Run the Q1 base case, settlement, and contract sensitivity study."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.community_models import CommunityModel, make_case, variant
from src.data_loader import load_community

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

# Contract grid of the sensitivity study. The base contract (beta = 0.75, f = 1.3) must be on it.
BETAS = (0.25, 0.5, 0.75, 1.0)
CAP_FACTORS = (0.78, 1.05, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 3.9)


if __name__ == "__main__":
    community = load_community("base", day="d1")
    case = make_case(community, name="base_d1")
    base_out = RESULTS / "q1_base_d1"
    sweep_out = RESULTS / "q1_sweep_d1"
    base_out.mkdir(parents=True, exist_ok=True)
    sweep_out.mkdir(parents=True, exist_ok=True)

    # Solve the three contract models and the no-cap validation case.
    models = {
        mode: CommunityModel(case, mode).solve()
        for mode in ("R", "I", "C")
    }
    limit = CommunityModel(case, "C", limit_case=True).solve()
    validation = pd.DataFrame([
        ("R cost matches the contract data", models["R"].obj, case.R_reference["cost_DKK"],
         abs(models["R"].obj - case.R_reference["cost_DKK"]) < 0.05),
        ("R import matches the contract data", models["R"].summary()["daily_import_kWh"],
         case.R_reference["daily_import_kWh"],
         abs(models["R"].summary()["daily_import_kWh"] - case.R_reference["daily_import_kWh"]) < 0.1),
        ("C limit case matches R", limit.obj, models["R"].obj,
         abs(limit.obj - models["R"].obj) < 1e-4),
        ("C costs no more than I", models["C"].obj, models["I"].obj,
         models["C"].obj <= models["I"].obj + 1e-4),
    ], columns=["check", "value", "reference", "pass"])
    validation.to_csv(base_out / "validation.csv", index=False)
    pd.DataFrame([model.summary() for model in models.values()]).to_csv(
        base_out / "summary.csv", index=False
    )

    # Compare every member's C settlement with their cost under R and I.
    costs = {
        mode: model.members_table()["total_cost"]
        for mode, model in models.items()
    }
    settlement = models["C"].members_table()
    settlement["cost_R"] = costs["R"]
    settlement["cost_I"] = costs["I"]
    settlement["C_minus_R"] = settlement["total_cost"] - settlement["cost_R"]
    settlement["C_minus_I"] = settlement["total_cost"] - settlement["cost_I"]
    settlement["IR_vs_R"] = settlement["C_minus_R"] <= 1e-4
    settlement["IR_vs_I"] = settlement["C_minus_I"] <= 1e-4

    # Scheme B: the manager returns the congestion rent (its budget surplus under the
    # dual prices) to the members in proportion to their cap share kappa_i, so that the
    # budget is balanced exactly. Scheme A is the plain dual settlement above.
    rent = models["C"].summary()["budget_surplus_DKK"]
    kappa = pd.Series({member.cid: member.kappa for member in case.members})
    kappa = kappa / kappa.sum()  # the shares in the contract file sum to 1.000001 (rounding)
    settlement["kappa"] = kappa
    settlement["rent_rebate"] = kappa * rent
    settlement["total_cost_B"] = settlement["total_cost"] - settlement["rent_rebate"]
    settlement["B_minus_R"] = settlement["total_cost_B"] - settlement["cost_R"]
    settlement["B_minus_I"] = settlement["total_cost_B"] - settlement["cost_I"]
    settlement["IR_vs_R_B"] = settlement["B_minus_R"] <= 1e-4
    settlement["IR_vs_I_B"] = settlement["B_minus_I"] <= 1e-4
    settlement.to_csv(base_out / "settlement_C.csv")

    by_type = settlement.groupby("archetype").agg(
        C_minus_R=("C_minus_R", "mean"),
        C_minus_I=("C_minus_I", "mean"),
        B_minus_R=("B_minus_R", "mean"),
        B_minus_I=("B_minus_I", "mean"),
        losers_vs_R_A=("IR_vs_R", lambda ok: int((~ok).sum())),
        losers_vs_I_A=("IR_vs_I", lambda ok: int((~ok).sum())),
        losers_vs_R_B=("IR_vs_R_B", lambda ok: int((~ok).sum())),
        losers_vs_I_B=("IR_vs_I_B", lambda ok: int((~ok).sum())),
    )
    by_type.to_csv(base_out / "settlement_by_type.csv")

    # Check scheme B: the payments now cover the manager's cost exactly, and the
    # members' total gain against R equals the community's gain R - C.
    gain_B = float((settlement["cost_R"] - settlement["total_cost_B"]).sum())
    budget_check = pd.DataFrame([
        ("rent returned = surplus", float(settlement["rent_rebate"].sum()), rent,
         abs(settlement["rent_rebate"].sum() - rent) < 1e-6),
        ("sum of gains vs R under B = R - C", gain_B, models["R"].obj - models["C"].obj,
         abs(gain_B - (models["R"].obj - models["C"].obj)) < 1e-4),
    ], columns=["check", "value", "reference", "pass"])
    validation = pd.concat([validation, budget_check], ignore_index=True)
    validation.to_csv(base_out / "validation.csv", index=False)

    # Save the hourly imports and internal prices.
    hourly = {mode: model.hourly() for mode, model in models.items()}
    hourly["C"].to_csv(base_out / "hourly_C.csv")
    pd.DataFrame({mode: table["import"] for mode, table in hourly.items()}).to_csv(
        base_out / "import_profiles.csv"
    )
    print(validation.to_string(index=False))

    # Compare the cost of I and C over cap factors and tariff discounts.
    rows = []
    reference_summary = models["R"].summary()
    reference_import = models["R"].import_profile()
    for beta in BETAS:
        for cap_factor in CAP_FACTORS:
            test_case = variant(case, beta=beta, f=cap_factor)
            reference_excess = np.maximum(reference_import - test_case.cap, 0)
            reference_row = dict(reference_summary)
            reference_row.update(
                beta=beta,
                f=cap_factor,
                alpha=test_case.alpha,
                sweep="grid",
                exceedance_kWh=float(reference_excess.sum()),
                hours_above_cap=int((reference_excess > 1e-6).sum()),
            )
            rows.append(reference_row)
            for mode in ("I", "C"):
                result = CommunityModel(test_case, mode).solve().summary()
                result.update(beta=beta, f=cap_factor, alpha=test_case.alpha, sweep="grid")
                rows.append(result)

    # Test the penalty at the base discount and cap.
    for alpha in (1, 2, 5, 10, 20):
        test_case = variant(case, alpha=alpha)
        reference_row = dict(reference_summary)
        reference_row.update(
            beta=test_case.beta,
            f=test_case.f,
            alpha=alpha,
            sweep="alpha",
        )
        rows.append(reference_row)
        for mode in ("I", "C"):
            result = CommunityModel(test_case, mode).solve().summary()
            result.update(beta=test_case.beta, f=test_case.f, alpha=alpha, sweep="alpha")
            rows.append(result)

    sweep = pd.DataFrame(rows)
    sweep.to_csv(sweep_out / "sweep_contract.csv", index=False)

    # Check: the grid point at the base contract reproduces the base case.
    at_base = sweep[(sweep["sweep"] == "grid") & np.isclose(sweep["beta"], case.beta)
                    & np.isclose(sweep["f"], case.f)].set_index("model")["community_cost_DKK"]
    grid_check = pd.DataFrame([
        (f"grid point at base contract = base case ({mode})", float(at_base[mode]), models[mode].obj,
         abs(at_base[mode] - models[mode].obj) < 1e-4)
        for mode in ("R", "I", "C")
    ], columns=["check", "value", "reference", "pass"])
    validation = pd.concat([validation, grid_check], ignore_index=True)
    validation.to_csv(base_out / "validation.csv", index=False)
    print(grid_check.to_string(index=False))
    print(f"Q1 results saved under {RESULTS}")