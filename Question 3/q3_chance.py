"""SDP-CC limits the probability of exceeding the import cap at any hour."""

from dataclasses import replace

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from q3_expected import CommunityModel, HOURS, PRICE_BOUNDS, TOL, replay, run_study


def add_chance(model, blocks, weights, epsilon):
    """Add one daily violation indicator per joint scenario."""
    missed_day = model.addVars(len(blocks), vtype=GRB.BINARY, name="cap_missed")
    for s, block in enumerate(blocks):
        model.addConstrs(
            (block["excess"][t] <= float(block["max_excess"][t]) * missed_day[s]
             for t in HOURS),
            name=f"chance_cap[{s}]",
        )
    model.addConstr(
        gp.quicksum(w * missed_day[s] for s, w in enumerate(weights)) <= epsilon,
        name="chance_probability",
    )


def fit_guides(cases, outside, epsilons, soft):
    """Fit one day-ahead schedule guide per target using only training data."""
    highest = max(cases, key=lambda case: sum(p.E_min for p in case.members))
    guides = {}
    for reserve in np.arange(0.0, 1.51, 0.25):
        # The reserve is for designing the guide. Bills use the actual cap.
        planning_case = replace(highest, cap=np.maximum(highest.cap - reserve, 0))
        central = CommunityModel(planning_case, "C").solve()
        with central.m:
            if central.status != "optimal":
                continue
            prices = central.lam().copy()
            targets = np.array([central.net(p.cid) for p in highest.members])
        if np.any((prices < PRICE_BOUNDS[0] - TOL) | (prices > PRICE_BOUNDS[1] + TOL)):
            continue
        rows = replay(cases, outside, prices, targets)
        breach_rate = np.mean([row["cap_breach"] for row in rows])
        surplus = np.mean([row["surplus_DKK"] for row in rows])
        ir_gaps = np.mean([[row[f"ir_gap_{p.cid}_DKK"] for p in highest.members] for row in rows], axis=0)
        slack = abs(surplus) + np.maximum(ir_gaps, 0).sum()
        if not soft and (abs(surplus) > TOL or ir_gaps.max() > TOL):
            continue
        for epsilon in epsilons:
            if epsilon not in guides and breach_rate <= epsilon + 1e-12:
                guides[epsilon] = (reserve, prices, targets, rows, slack)
        if len(guides) == len(set(epsilons)):
            break
    return guides


if __name__ == "__main__":
    run_study("chance", add_chance, fit_guides)
