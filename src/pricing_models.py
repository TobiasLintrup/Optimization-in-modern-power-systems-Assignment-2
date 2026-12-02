"""The manager's pricing model for Question 2."""
from __future__ import annotations

from time import perf_counter

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

from .community_models import Case
from .member_models import HOURS, add_member_kkt, add_member_primal

TOL = 1e-5


class PricingModel:
    """Choose prices and member schedules while enforcing each member's best response."""

    def __init__(
        self,
        case: Case,
        bb: str | None = None,
        ir: str | None = None,
        ref_costs: dict | None = None,
        ir_soft: bool = False,
        ir_penalty: float = 1000.0,
        price: str = "uniform",
        x_bounds: tuple[float, float] = (-5.0, 20.0),
        fix_x=None,
        reg: float = 0.0,
        M_D: float = 100.0,
        end_soc: str = "equal",
        name: str | None = None,
    ):
        self.case = case
        self.bb = bb
        self.ir = ir
        self.ir_soft = ir_soft
        self.price = price
        self.ref_costs = ref_costs or {}
        self.M_D = M_D
        self.cids = [member.cid for member in case.members]
        self.name = name or self.label()
        self.m = gp.Model(self.name)
        self.m.Params.OutputFlag = 0

        # Set one hourly price for everyone, or a separate price for each member.
        lower, upper = x_bounds
        if price == "uniform":
            price_vars = self.m.addVars(HOURS, lb=lower, ub=upper, name="x")
            self.x = {(cid, t): price_vars[t] for cid in self.cids for t in HOURS}
        elif price == "per_member":
            price_vars = self.m.addVars(self.cids, HOURS, lb=lower, ub=upper, name="x")
            self.x = {(cid, t): price_vars[cid, t] for cid in self.cids for t in HOURS}
        else:
            raise ValueError("price must be 'uniform' or 'per_member'")
        self.price_vars = price_vars
        if fix_x is not None:
            for (_, hour), price_var in self.x.items():
                price_var.LB = price_var.UB = float(fix_x[hour])

        # Add each member's operating model and its KKT conditions.
        self.mem = {}
        self.kkt = {}
        for member in case.members:
            cid = member.cid
            variables = add_member_primal(self.m, member, cid, end_soc)
            self.mem[cid] = variables
            member_prices = {t: self.x[cid, t] for t in HOURS}
            self.kkt[cid] = add_member_kkt(self.m, variables, member_prices, M_D)

        # Add the community meter, import cap, and cost.
        self.grid = {}
        self.grid["P_imp"] = self.m.addVars(HOURS, lb=0.0, name="P_imp")
        self.grid["P_exp"] = self.m.addVars(HOURS, lb=0.0, name="P_exp")
        self.grid["w"] = self.m.addVars(HOURS, lb=0.0, name="w")
        self.grid["balance"] = self.m.addConstrs(
            (
                self.grid["P_imp"][t] - self.grid["P_exp"][t]
                - gp.quicksum(self.mem[cid]["q"][t] for cid in self.cids)
                == 0
                for t in HOURS
            ),
            name="balance",
        )
        self.grid["cap"] = self.m.addConstrs(
            (self.grid["P_imp"][t] - self.grid["w"][t] <= case.cap[t] for t in HOURS),
            name="cap",
        )
        self.grid["manager_cost"] = gp.quicksum(
            case.p_imp_disc[t] * self.grid["P_imp"][t]
            - case.p_exp_disc[t] * self.grid["P_exp"][t]
            + case.alpha * self.grid["w"][t]
            for t in HOURS
        )
        self.grid["own_cost"] = gp.quicksum(
            self.mem[cid]["own_cost"] for cid in self.cids
        )
        self.grid["collected"] = gp.quicksum(
            self.kkt[cid]["payment"] for cid in self.cids
        )
        self.grid["community_cost"] = self.grid["manager_cost"] + self.grid["own_cost"]

        # Add budget balance and individual rationality constraints when requested.
        if bb == "eq":
            self.m.addConstr(self.grid["collected"] == self.grid["manager_cost"], name="BB")
        elif bb == "geq":
            self.m.addConstr(self.grid["collected"] >= self.grid["manager_cost"], name="BB")
        elif bb is not None:
            raise ValueError("bb must be None, 'eq', or 'geq'")

        self.slack = {}
        if ir is not None:
            if ir not in ("I", "R", "best"):
                raise ValueError("ir must be 'I', 'R', or 'best'")
            for cid in self.cids:
                upper_bound = self.ir_reference()[cid]
                if ir_soft:
                    self.slack[cid] = self.m.addVar(lb=0.0, name=f"sIR[{cid}]")
                    upper_bound += self.slack[cid]
                self.m.addConstr(
                    self.kkt[cid]["D"] <= upper_bound,
                    name=f"IR[{cid}]",
                )

        # A small regularization selects prices near the discounted import price.
        objective = 1.0 * self.grid["community_cost"]
        if self.slack:
            objective += ir_penalty * gp.quicksum(self.slack.values())
        if reg > 0 and price == "uniform" and fix_x is None:
            deviations = self.m.addVars(HOURS, lb=0.0, name="xdev")
            self.m.addConstrs(
                (deviations[t] >= price_vars[t] - case.p_imp_disc[t] for t in HOURS),
                name="xdev_up",
            )
            self.m.addConstrs(
                (deviations[t] >= case.p_imp_disc[t] - price_vars[t] for t in HOURS),
                name="xdev_down",
            )
            objective += reg * deviations.sum()
        self.m.setObjective(objective, GRB.MINIMIZE)

    # Build a short model name from its active requirements.
    def label(self) -> str:
        parts = ["cap"] if self.bb is None and self.ir is None else []
        if self.bb:
            parts.append("BB" if self.bb == "eq" else "BB>=")
        if self.ir:
            parts.append(f"IR({self.ir})" + ("~" if self.ir_soft else ""))
        if self.price == "per_member":
            parts.append("disc")
        return "DP^" + ",".join(parts)

    # Return the cost limit for one member under the selected benchmark.
    def ir_reference(self) -> dict:
        if self.ir == "I":
            return self.ref_costs["I"]
        if self.ir == "R":
            return self.ref_costs["R"]
        if self.ir == "best":
            return {
                cid: min(self.ref_costs["I"][cid], self.ref_costs["R"][cid])
                for cid in self.cids
            }
        raise ValueError("ir must be 'I', 'R', or 'best'")

    # Fix all schedules to the community model's dispatch.
    def fix_dispatch(self, dispatch: dict, tol: float = 1e-7) -> PricingModel:
        for cid in self.cids:
            for name, variables in self.mem[cid].items():
                if name in ("l", "dp", "dm", "pv", "ch", "dis", "soc"):
                    for hour, variable in variables.items():
                        variable.LB = variable.UB = dispatch[cid][name][hour]
        for name in ("P_imp", "P_exp", "w"):
            for hour, variable in self.grid[name].items():
                variable.LB = variable.UB = dispatch["grid"][name][hour]
        self.m.update()

        # If a fixed slack is positive, its matching dual must be zero.
        for cid in self.cids:
            for slack, _, _, _, _, binary in self.kkt[cid]["comp"]:
                if self._fixed_value(slack) > tol:
                    binary.UB = 0
                else:
                    binary.LB = 1
        return self

    # Evaluate an expression whose variables all have fixed bounds.
    def _fixed_value(self, expression) -> float:
        if isinstance(expression, (gp.Var, int, float)):
            return expression.LB if isinstance(expression, gp.Var) else float(expression)
        return expression.getConstant() + sum(
            expression.getCoeff(i) * expression.getVar(i).LB
            for i in range(expression.size())
        )

    # Solve the Gurobi model.
    def solve(self, time_limit: float | None = None, mip_gap: float | None = None):
        start = perf_counter()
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
        self.runtime = perf_counter() - start
        self.feasible = self.m.SolCount > 0
        if self.feasible:
            self.obj = self.m.ObjVal
            self.gap = self.m.MIPGap if self.m.IsMIP else 0.0
        return self

    # Read values from a solved Gurobi model.
    def val(self, value) -> float:
        return float(value) if isinstance(value, (int, float)) else value.X

    def ev(self, expression) -> float:
        if isinstance(expression, (int, float)):
            return float(expression)
        if isinstance(expression, gp.Var):
            return self.val(expression)
        return expression.getConstant() + sum(
            expression.getCoeff(i) * self.val(expression.getVar(i))
            for i in range(expression.size())
        )

    # Report the number of variables and constraints in the model.
    def size(self) -> dict:
        self.m.update()
        return {
            "variables": self.m.NumVars,
            "binaries": self.m.NumBinVars,
            "constraints": self.m.NumConstrs,
        }

    # Return the prices chosen by the manager.
    def prices(self) -> pd.DataFrame:
        if self.price == "uniform":
            values = [self.val(self.price_vars[t]) for t in HOURS]
            return pd.DataFrame({"x": values}, index=pd.Index(HOURS, name="hour"))
        values = {
            cid: [self.val(self.price_vars[cid, t]) for t in HOURS]
            for cid in self.cids
        }
        return pd.DataFrame(values, index=pd.Index(HOURS, name="hour"))

    # Summarize member costs, payments, and IR slack.
    def members_table(self) -> pd.DataFrame:
        rows = []
        for cid in self.cids:
            v = self.mem[cid]
            k = self.kkt[cid]
            net = np.array([self.ev(v["q"][t]) for t in HOURS])
            price = np.array([self.val(self.x[cid, t]) for t in HOURS])
            row = {
                "member": cid,
                "archetype": v["p"].archetype,
                "net_import_kWh": net.sum(),
                "payment": self.ev(k["payment"]),
                "payment_primal": float(price @ net),
                "pv_cost": self.ev(v["pv_cost"]),
                "disutility": self.ev(v["disutility"]),
                "total_cost": self.ev(k["D"]),
                "shifted_kWh": sum(self.val(v["dm"][t]) for t in HOURS),
            }
            for benchmark in ("R", "I"):
                if benchmark in self.ref_costs:
                    row[f"vs_{benchmark}"] = row["total_cost"] - self.ref_costs[benchmark][cid]
            if cid in self.slack:
                row["IR_slack"] = self.val(self.slack[cid])
            rows.append(row)
        return pd.DataFrame(rows).set_index("member")

    # Build an hourly table for the community meter.
    def hourly(self) -> pd.DataFrame:
        table = pd.DataFrame(index=pd.Index(HOURS, name="hour"))
        table["price_DA"] = self.case.p
        table["p_imp_disc"] = self.case.p_imp_disc
        table["p_exp_disc"] = self.case.p_exp_disc
        table["cap"] = self.case.cap
        if self.price == "uniform":
            table["x"] = [self.val(self.price_vars[t]) for t in HOURS]
        table["import"] = [self.val(self.grid["P_imp"][t]) for t in HOURS]
        table["export"] = [self.val(self.grid["P_exp"][t]) for t in HOURS]
        table["exceedance"] = np.maximum(0.0, table["import"] - table["cap"])
        return table

    # Return the main costs and budget results.
    def summary(self, C_cost: float | None = None, R_cost: float | None = None) -> dict:
        hourly = self.hourly()
        members = self.members_table()
        community_cost = self.ev(self.grid["community_cost"])
        summary = {
            "model": self.name,
            "case": self.case.name,
            "status": self.status,
            "community_cost_DKK": community_cost,
            "exceedance_kWh": hourly["exceedance"].sum(),
            "peak_import_kW": hourly["import"].max(),
            "manager_cost_DKK": self.ev(self.grid["manager_cost"]),
            "payments_collected_DKK": members["payment"].sum(),
            "budget_surplus_DKK": members["payment"].sum() - self.ev(self.grid["manager_cost"]),
        }
        if C_cost is not None and R_cost is not None and abs(R_cost - C_cost) > 1e-9:
            summary["value_recovered_pct"] = 100 * (R_cost - community_cost) / (R_cost - C_cost)
        for benchmark in ("R", "I"):
            name = f"vs_{benchmark}"
            if name in members:
                worse = members[name] > 1e-4
                summary[f"worse_than_{benchmark}"] = int(worse.sum())
                summary[f"max_loss_vs_{benchmark}_DKK"] = float(members[name].max())
        if self.slack:
            slack = members["IR_slack"]
            summary["IR_slack_total_DKK"] = float(slack.sum())
            summary["blocking_members"] = ", ".join(slack[slack > 1e-4].index)
        summary.update({"runtime_s": self.runtime, "mip_gap": self.gap, **self.size()})
        return summary

    # Check strong duality and complementary slackness after solving.
    def checks(self) -> dict:
        duality_error = 0.0
        complementarity_error = 0.0
        duals_at_limit = 0
        for cid in self.cids:
            k = self.kkt[cid]
            net = np.array([self.ev(self.mem[cid]["q"][t]) for t in HOURS])
            price = np.array([self.val(self.x[cid, t]) for t in HOURS])
            duality_error = max(
                duality_error,
                abs(self.ev(k["payment"]) - float(price @ net)),
            )
            for slack, dual, _, M_D, _, _ in k["comp"]:
                complementarity_error = max(
                    complementarity_error,
                    abs(self.ev(slack) * self.val(dual)),
                )
                duals_at_limit += int(M_D == self.M_D and self.val(dual) > 0.99 * M_D)
        return {
            "strong_duality_residual_DKK": duality_error,
            "complementarity_residual": complementarity_error,
            "duals_at_bigM": duals_at_limit,
        }

    # Find member-hours where another schedule has the same cost.
    def indifferent_member_hours(self, tol: float = 1e-5) -> pd.DataFrame:
        rows = []
        for cid in self.cids:
            v = self.mem[cid]
            p = v["p"]
            mu_energy = self.val(self.kkt[cid]["muE"])
            for hour in HOURS:
                price_gap = self.val(self.x[cid, hour]) - mu_energy
                if abs(price_gap - p.cL) < tol and p.l_ref[hour] > p.l_lo[hour] + 1e-9:
                    rows.append((cid, p.archetype, hour, "load: reference to lower bound"))
                elif abs(price_gap + p.cL) < tol and p.l_hi[hour] > p.l_ref[hour] + 1e-9:
                    rows.append((cid, p.archetype, hour, "load: reference to upper bound"))
                if hour in v["pv_hours"] and abs(self.val(self.x[cid, hour]) - p.c_pv) < tol:
                    rows.append((cid, p.archetype, hour, "PV: use or curtail"))
        return pd.DataFrame(rows, columns=["member", "archetype", "hour", "indifferent_between"])


# Solve each member's own problem at the prices chosen by the manager.
def best_response_check(case: Case, model: PricingModel) -> pd.DataFrame:
    rows = []
    own_imports = {}
    for cid in model.cids:
        member = model.mem[cid]["p"]
        prices = {t: model.val(model.x[cid, t]) for t in HOURS}
        member_model = gp.Model(f"BR_{cid}")
        member_model.Params.OutputFlag = 0
        variables = add_member_primal(
            member_model,
            member,
            cid,
            model.mem[cid]["end_soc"],
        )
        member_model.setObjective(
            gp.quicksum(prices[t] * variables["q"][t] for t in HOURS)
            + variables["own_cost"],
            GRB.MINIMIZE,
        )
        member_model.optimize()

        load_best = np.array([variables["l"][t].X for t in HOURS])
        load_chosen = np.array([model.mem[cid]["l"][t].X for t in HOURS])
        own_imports[cid] = np.array([variables["q"][t].getValue() for t in HOURS])
        anticipated_cost = model.ev(model.kkt[cid]["D"])
        rows.append({
            "member": cid,
            "anticipated_cost": anticipated_cost,
            "best_response_cost": member_model.ObjVal,
            "cost_gap_DKK": anticipated_cost - member_model.ObjVal,
            "max_load_difference_kWh": float(np.abs(load_best - load_chosen).max()),
        })

    result = pd.DataFrame(rows).set_index("member")
    total_import = sum(own_imports.values())
    result.attrs["import_own_tiebreak"] = np.maximum(total_import, 0.0)
    result.attrs["exceedance_own_tiebreak_kWh"] = float(
        np.maximum(total_import - case.cap, 0.0).sum()
    )
    return result
