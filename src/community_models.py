"""The R, I, and C community models used to build the Q2 benchmarks."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

from .member_models import HOURS, MemberParams, add_member_primal, params_from_inputdata


@dataclass
class Case:
    """Prices, tariffs, cap, and members for one day."""

    name: str
    day: str
    members: list[MemberParams]
    p: np.ndarray
    tau_imp: float
    tau_exp: float
    beta: float
    alpha: float
    cap: np.ndarray
    f: float
    R_reference: dict

    @property
    def p_imp_disc(self) -> np.ndarray:
        return self.p + (1 - self.beta) * self.tau_imp

    @property
    def p_exp_disc(self) -> np.ndarray:
        return self.p - (1 - self.beta) * self.tau_exp

    def member(self, cid: str) -> MemberParams:
        return next(member for member in self.members if member.cid == cid)


# Convert the loaded community data to the model's parameter format.
def make_case(community, name: str = "base") -> Case:
    contract = community.contract
    return Case(
        name=name,
        day=community.day,
        members=[
            params_from_inputdata(member, kappa=contract.share[member.consumer_id])
            for member in community.members
        ],
        p=np.asarray(community.energy_price, dtype=float),
        tau_imp=float(community.import_tariff),
        tau_exp=float(community.export_tariff),
        beta=float(contract.tariff_discount_ratio),
        alpha=float(contract.penalty_DKK_per_kWh),
        cap=np.asarray(contract.capacity_limit_kW, dtype=float),
        f=float(contract.capacity_limit_daily_energy_factor),
        R_reference=dict(contract.reference_model_R),
    )


# Make a copy with different contract values for a sensitivity run.
def variant(case: Case, name: str | None = None, beta: float | None = None,
            alpha: float | None = None, f: float | None = None) -> Case:
    new_case = copy.deepcopy(case)
    if beta is not None:
        new_case.beta = float(beta)
    if alpha is not None:
        new_case.alpha = float(alpha)
    if f is not None:
        new_case.cap = case.cap * float(f) / case.f
        new_case.f = float(f)
    new_case.name = name or f"{case.name}[beta={new_case.beta:g},alpha={new_case.alpha:g},f={new_case.f:g}]"
    return new_case


class CommunityModel:
    """Solve model R, I, or C."""

    def __init__(self, case: Case, mode: str, end_soc: str = "equal", limit_case: bool = False):
        if mode not in ("R", "I", "C"):
            raise ValueError("mode must be 'R', 'I', or 'C'")
        self.case = case
        self.mode = mode
        self.limit_case = limit_case
        self.m = gp.Model(mode)
        self.m.Params.OutputFlag = 0
        self.mem = {
            member.cid: add_member_primal(self.m, member, member.cid, end_soc)
            for member in case.members
        }
        self.grid = {}

        # R uses full tariffs, I uses each member's cap share, and C uses one community meter.
        if mode == "R":
            for member in case.members:
                self._member_meter(member, discount=0.0, cap_share=None)
        elif mode == "I":
            for member in case.members:
                self._member_meter(member, discount=case.beta, cap_share=member.kappa)
        else:
            self._community_meter()

        member_cost = gp.quicksum(v["own_cost"] for v in self.mem.values())
        grid_cost = gp.quicksum(self.grid_cost_terms())
        self.m.setObjective(member_cost + grid_cost, GRB.MINIMIZE)

    # Add a separate meter for one member in models R and I.
    def _member_meter(self, member: MemberParams, discount: float, cap_share: float | None):
        v = self.mem[member.cid]
        v["imp"] = self.m.addVars(HOURS, lb=0.0, name=f"imp[{member.cid}]")
        v["exp"] = self.m.addVars(HOURS, lb=0.0, name=f"exp[{member.cid}]")
        self.m.addConstrs(
            (v["q"][t] == v["imp"][t] - v["exp"][t] for t in HOURS),
            name=f"meter[{member.cid}]",
        )
        v["energy"] = gp.quicksum(
            self.case.p[t] * (v["imp"][t] - v["exp"][t]) for t in HOURS
        )
        v["tariff"] = (1 - discount) * gp.quicksum(
            self.case.tau_imp * v["imp"][t] + self.case.tau_exp * v["exp"][t]
            for t in HOURS
        )
        v["penalty"] = 0.0
        if cap_share is not None:
            v["w"] = self.m.addVars(HOURS, lb=0.0, name=f"w[{member.cid}]")
            self.m.addConstrs(
                (v["imp"][t] - v["w"][t] <= cap_share * self.case.cap[t] for t in HOURS),
                name=f"capI[{member.cid}]",
            )
            v["penalty"] = self.case.alpha * v["w"].sum()

    # Add one meter and one cap for model C.
    def _community_meter(self):
        case, grid = self.case, self.grid
        grid["P_imp"] = self.m.addVars(HOURS, lb=0.0, name="P_imp")
        grid["P_exp"] = self.m.addVars(HOURS, lb=0.0, name="P_exp")
        grid["w"] = self.m.addVars(HOURS, lb=0.0, name="w")
        grid["balance"] = self.m.addConstrs(
            (
                grid["P_imp"][t] - grid["P_exp"][t]
                - gp.quicksum(v["q"][t] for v in self.mem.values())
                == 0
                for t in HOURS
            ),
            name="balance",
        )
        grid["energy"] = gp.quicksum(
            case.p[t] * (grid["P_imp"][t] - grid["P_exp"][t]) for t in HOURS
        )

        # The limit case checks that C matches R when its special contract rules are removed.
        if self.limit_case:
            for member in case.members:
                self._member_meter(member, discount=0.0, cap_share=None)
                self.mem[member.cid]["energy"] = 0.0
            grid["tariff"] = 0.0
            grid["penalty"] = 0.0
            return

        grid["cap"] = self.m.addConstrs(
            (grid["P_imp"][t] - grid["w"][t] <= case.cap[t] for t in HOURS),
            name="cap",
        )
        grid["tariff"] = (1 - case.beta) * gp.quicksum(
            case.tau_imp * grid["P_imp"][t] + case.tau_exp * grid["P_exp"][t]
            for t in HOURS
        )
        grid["penalty"] = case.alpha * grid["w"].sum()

    # Return the grid-cost expressions for the selected model.
    def grid_cost_terms(self) -> list:
        if self.mode == "C":
            costs = [self.grid["energy"], self.grid["tariff"], self.grid["penalty"]]
            if self.limit_case:
                costs.extend(v["tariff"] for v in self.mem.values())
            return costs
        return [
            v[cost_name]
            for v in self.mem.values()
            for cost_name in ("energy", "tariff", "penalty")
        ]

    # Solve the Gurobi model and record its result.
    def solve(self, time_limit: float | None = None, mip_gap: float | None = None):
        if time_limit is not None:
            self.m.Params.TimeLimit = time_limit
        if mip_gap is not None:
            self.m.Params.MIPGap = mip_gap
        self.m.optimize()
        self.status = {
            GRB.OPTIMAL: "optimal",
            GRB.TIME_LIMIT: "time_limit",
            GRB.INFEASIBLE: "infeasible",
            GRB.INF_OR_UNBD: "infeasible",
        }.get(self.m.Status, str(self.m.Status))
        self.feasible = self.m.SolCount > 0
        if self.feasible:
            self.obj = self.m.ObjVal
            self.gap = self.m.MIPGap if self.m.IsMIP else 0.0
        return self

    # Read values from a solved Gurobi model.
    def val(self, value) -> float:
        return float(value) if isinstance(value, (int, float)) else value.X

    def dual(self, constraint) -> float:
        return constraint.Pi

    def ev(self, expression) -> float:
        if isinstance(expression, (int, float)):
            return float(expression)
        if isinstance(expression, gp.Var):
            return self.val(expression)
        return expression.getConstant() + sum(
            expression.getCoeff(i) * self.val(expression.getVar(i))
            for i in range(expression.size())
        )

    # Return the community import profile.
    def import_profile(self) -> np.ndarray:
        if self.mode == "C":
            return np.array([self.val(self.grid["P_imp"][t]) for t in HOURS])
        return np.array([
            sum(self.val(v["imp"][t]) for v in self.mem.values())
            for t in HOURS
        ])

    # Return the internal price in model C.
    def lam(self) -> np.ndarray:
        return np.array([self.dual(self.grid["balance"][t]) for t in HOURS])

    # Build a table with hourly prices, imports, and cap exceedance.
    def hourly(self) -> pd.DataFrame:
        case = self.case
        table = pd.DataFrame(index=pd.Index(HOURS, name="hour"))
        table["price_DA"] = case.p
        table["cap"] = case.cap
        table["import"] = self.import_profile()
        if self.mode == "C":
            table["export"] = [self.val(self.grid["P_exp"][t]) for t in HOURS]
            table["lambda"] = self.lam()
            if "cap" in self.grid:
                table["cap_rent"] = [-self.dual(self.grid["cap"][t]) for t in HOURS]
        table["exceedance"] = np.maximum(0.0, table["import"] - table["cap"])
        return table

    # Return a member's net import for each hour.
    def net(self, cid: str) -> np.ndarray:
        return np.array([self.ev(self.mem[cid]["q"][t]) for t in HOURS])

    # Summarize each member's costs and settlement.
    def members_table(self) -> pd.DataFrame:
        rows = []
        lam = self.lam() if self.mode == "C" and not self.limit_case else None
        for member in self.case.members:
            v = self.mem[member.cid]
            net = self.net(member.cid)
            row = {
                "member": member.cid,
                "archetype": member.archetype,
                "net_import_kWh": net.sum(),
                "pv_cost": self.ev(v["pv_cost"]),
                "disutility": self.ev(v["disutility"]),
                "shifted_kWh": sum(self.val(v["dm"][t]) for t in HOURS),
            }
            if lam is not None:
                row["grid_payment"] = float(lam @ net)
            elif self.limit_case:
                row["grid_payment"] = float(self.case.p @ net) + self.ev(v["tariff"])
            else:
                row["grid_payment"] = sum(
                    self.ev(v[name]) for name in ("energy", "tariff", "penalty")
                )
            row["total_cost"] = row["grid_payment"] + row["pv_cost"] + row["disutility"]
            rows.append(row)
        return pd.DataFrame(rows).set_index("member")

    # Save the member and grid decisions for the pricing model.
    def dispatch(self) -> dict:
        result = {}
        for cid, v in self.mem.items():
            result[cid] = {
                name: {t: self.val(value) for t, value in v[name].items()}
                for name in ("l", "dp", "dm", "pv", "ch", "dis", "soc")
                if name in v
            }
        result["grid"] = {
            name: {t: self.val(value) for t, value in self.grid[name].items()}
            for name in ("P_imp", "P_exp", "w")
        }
        return result

    # Return the cap penalty actually paid to the DSO (0 in R and in the limit case).
    # In I it is paid on each member's own exceedance of its individual cap, so it can be
    # positive even when the aggregated import stays below the community cap.
    def penalty_paid(self) -> float:
        if self.mode == "C":
            return self.ev(self.grid["penalty"])
        return sum(self.ev(v["penalty"]) for v in self.mem.values())

    # Report the main results for this model.
    def summary(self) -> dict:
        hourly = self.hourly()
        summary = {
            "model": self.mode + ("_limit" if self.limit_case else ""),
            "case": self.case.name,
            "community_cost_DKK": self.obj,
            "daily_import_kWh": hourly["import"].sum(),
            "peak_import_kW": hourly["import"].max(),
            "exceedance_kWh": hourly["exceedance"].sum(),
            "hours_above_cap": int((hourly["exceedance"] > 1e-6).sum()),
            "own_cost_DKK": sum(self.ev(v["own_cost"]) for v in self.mem.values()),
            "penalty_DKK": self.penalty_paid(),
        }
        if self.mode == "C" and not self.limit_case:
            manager_cost = sum(self.ev(self.grid[name]) for name in ("energy", "tariff", "penalty"))
            collected = float(self.lam() @ (hourly["import"] - hourly["export"]))
            summary.update({
                "manager_cost_DKK": manager_cost,
                "payments_collected_DKK": collected,
                "budget_surplus_DKK": collected - manager_cost,
                "hours_cap_binding": int((hourly["cap_rent"] > 1e-6).sum()),
            })
        return summary