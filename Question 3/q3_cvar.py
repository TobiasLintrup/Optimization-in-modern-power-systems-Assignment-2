"""SDP-CVaR adds a weighted upper-tail cost to the expected-cost objective."""

import gurobipy as gp
from gurobipy import GRB

from q3_expected import run_study


def add_cvar(model, costs, weights, confidence):
    """Return the linear CVaR expression for scenario costs in DKK."""
    threshold = model.addVar(lb=-GRB.INFINITY, name="cvar_threshold")
    excess = model.addVars(len(costs), name="cvar_excess")
    for s, cost in enumerate(costs):
        model.addConstr(excess[s] >= cost - threshold, name=f"cvar_tail[{s}]")
    return threshold + gp.quicksum(w * excess[s] for s, w in enumerate(weights)) / (1 - confidence)


if __name__ == "__main__":
    run_study("cvar", add_cvar)
