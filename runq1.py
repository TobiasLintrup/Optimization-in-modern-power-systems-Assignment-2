"""Run the Q1 base case, settlement, and contract sensitivity study."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.community_models import CommunityModel, make_case, variant
from src.data_loader import load_community

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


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
    settlement.to_csv(base_out / "settlement_C.csv")
    settlement.groupby("archetype")[["C_minus_R", "C_minus_I"]].mean().to_csv(
        base_out / "settlement_by_type.csv"
    )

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
    for beta in (0.25, 0.5, 0.75, 1.0):
        for cap_factor in (1.1, 1.2, 1.3, 1.5, 1.75, 2.0):
            test_case = variant(case, beta=beta, f=cap_factor)
            reference_row = dict(reference_summary)
            reference_row.update(
                beta=beta,
                f=cap_factor,
                alpha=test_case.alpha,
                sweep="grid",
                exceedance_kWh=float(np.maximum(reference_import - test_case.cap, 0).sum()),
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

    pd.DataFrame(rows).to_csv(sweep_out / "sweep_contract.csv", index=False)
    print(f"Q1 results saved under {RESULTS}")
