"""SDP-E minimizes expected community cost with expected budget balance and IR.

Run this file for the deterministic baseline and the scenario-count study.
All three Q3 scripts use the same member models, draws, and evaluation.
"""

import argparse
import json
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results"
sys.path.insert(0, str(ROOT))

from src import scenario_generation as sg
from src.community_models import CommunityModel, make_case
from src.data_loader import load_community
from src.member_models import HOURS, add_member_kkt, add_member_primal
from src.pricing_models import PricingModel

TRAIN_SEED, TEST_SEED = 467501, 467502
TOL = 1e-5
PRICE_BOUNDS = (-5.0, 20.0)
SOFT_WEIGHT = 10
STATUS = {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time_limit",
          GRB.INFEASIBLE: "infeasible", GRB.INF_OR_UNBD: "infeasible_or_unbounded"}


def scenario_case(base, draw):
    """Apply one official preference draw to the Q2 case, keeping the contract fixed."""
    members = []
    for member in base.members:
        load = next(a for a in draw["members"][member.cid].values() if "load_id" in a)
        ref = member.L_max * np.asarray(load["reference_load_capacity_factor"])
        members.append(replace(
            member, l_ref=ref, l_lo=np.maximum(0, ref - member.Delta),
            l_hi=np.minimum(member.L_max, ref + member.Delta),
            E_min=float(load["min_total_energy_per_day_kWh"]),
            cL=load["linear_disutility_DKK_per_kWh"],
        ))
    return replace(base, members=members)


def outside_costs(case, reference):
    """Return each member's outside cost in DKK under I, R, or the cheaper one."""
    costs = []
    for mode in ("I", "R") if reference == "best" else (reference,):
        benchmark = CommunityModel(case, mode).solve()
        with benchmark.m:
            if benchmark.status != "optimal":
                raise RuntimeError(f"Outside option {mode} returned {benchmark.status}")
            costs.append(benchmark.members_table().loc[
                [p.cid for p in case.members], "total_cost"].to_numpy())
    return np.min(costs, axis=0)


def meter(model, case, members, s):
    """Add exact netted grid flows and charge the contract for actual excess."""
    max_import = sum(p.l_hi + p.P_ch for p in case.members)
    max_export = np.maximum(0, sum(p.pv_max + p.P_dis - p.l_lo for p in case.members))
    max_excess = np.maximum(0, max_import - case.cap)
    imp = model.addVars(HOURS, ub=max_import.tolist(), name=f"import[{s}]")
    exp = model.addVars(HOURS, ub=max_export.tolist(), name=f"export[{s}]")
    excess = model.addVars(HOURS, ub=max_excess.tolist(), name=f"excess[{s}]")

    for t in HOURS:
        model.addConstr(imp[t] - exp[t] == gp.quicksum(v["q"][t] for v in members))
        if max_export[t] > 0 and max_import[t] > 0:
            importing = model.addVar(vtype=GRB.BINARY, name=f"importing[{s},{t}]")
            model.addConstr(imp[t] <= max_import[t] * importing)
            model.addConstr(exp[t] <= max_export[t] * (1 - importing))
        if max_excess[t] > 0:
            if case.cap[t] > 0:
                above = model.addVar(vtype=GRB.BINARY, name=f"above_cap[{s},{t}]")
                model.addConstr(excess[t] >= imp[t] - case.cap[t])
                model.addConstr(excess[t] <= max_excess[t] * above)
                model.addConstr(excess[t] <= imp[t] - case.cap[t] * above)
            else:
                model.addConstr(excess[t] == imp[t] - case.cap[t])

    grid_cost = gp.quicksum(
        case.p_imp_disc[t] * imp[t] - case.p_exp_disc[t] * exp[t] + case.alpha * excess[t]
        for t in HOURS
    )
    return {"import": imp, "export": exp, "excess": excess,
            "max_excess": max_excess, "grid_cost": grid_cost}


def fixed_response(case, prices, get_active=False, targets=None):
    """Solve independent member LPs at one fixed price vector."""
    with gp.Model("fixed_price_response") as model:
        model.Params.OutputFlag = 0
        # One block-diagonal LP, with no constraints linking different members.
        members = [add_member_primal(model, member, member.cid) for member in case.members]
        costs = [v["own_cost"] + gp.quicksum(prices[t] * v["q"][t] for t in HOURS)
                 for v in members]
        model.setObjective(gp.quicksum(costs))
        model.optimize()
        if model.Status != GRB.OPTIMAL:
            raise RuntimeError(f"Fixed-price response returned status {model.Status}")

        if targets is not None:
            # Each member retains their price-optimal bill plus operating cost.
            # The secondary objective selects the net schedule closest to their guide.
            optima = [cost.getValue() for cost in costs]
            for cost, optimum in zip(costs, optima):
                model.addConstr(cost <= optimum + 1e-8)
            model.Params.Threads = 1
            model.setObjective(gp.quicksum(
                (v["q"][t] - target[t]) * (v["q"][t] - target[t])
                for v, target in zip(members, targets) for t in HOURS
            ))
            model.optimize()
            if model.Status != GRB.OPTIMAL:
                raise RuntimeError(f"Guided response returned status {model.Status}")
            if max(cost.getValue() - optimum for cost, optimum in zip(costs, optima)) > TOL:
                raise RuntimeError("The schedule guide changed a member's primary optimum")
        net = np.array([[v["q"][t].getValue() for t in HOURS] for v in members])
        own = np.array([[v[key].getValue() for key in ("pv_cost", "disutility")]
                        for v in members])
        active = []
        if get_active:
            # Positive LP multipliers identify bounds that every optimal response shares.
            for v in members:
                bounds = {"Emin": v["min_energy"].Pi > 1e-8}
                for key, lower, upper in (
                    ("l", "llo", "lhi"), ("dp", "dp", None), ("dm", "dm", None),
                    ("pv", "pv0", "pv1"), ("ch", "ch0", "ch1"),
                    ("dis", "dis0", "dis1"), ("soc", "s0", "s1"),
                ):
                    for t, var in v.get(key, {}).items():
                        bounds[lower, t] = var.RC > 1e-8
                        if upper:
                            bounds[upper, t] = var.RC < -1e-8
                active.append(bounds)
        return net, own, active


def value(solution, expression):
    """Read a variable or a linear expression from a saved solution vector."""
    if isinstance(expression, gp.Var):
        return solution[expression.index]
    return expression.getConstant() + sum(
        expression.getCoeff(i) * solution[expression.getVar(i).index]
        for i in range(expression.size())
    )


def bound_key(name):
    """Read the Q2 bound name and hour from its complementarity record."""
    kind, suffix = name.split("[", 1)
    return kind if kind == "Emin" else (kind, int(suffix.rsplit(",", 1)[1][:-1]))


def share_patterns(model, member, kkt, patterns):
    """Give identical follower subproblems the same KKT binary choices."""
    load = ("load", member.cL, member.E_min, tuple(member.l_ref), tuple(member.l_lo), tuple(member.l_hi))
    pv = ("pv", member.c_pv, tuple(member.pv_max))
    battery = ("battery", member.S_max, member.P_ch, member.P_dis, member.eta_ch,
               member.eta_dis, member.S_init)
    repeated = []
    # Load, PV, and battery are separate decisions at a posted price. For identical
    # subproblems a single optimal dual is compatible with every optimal dispatch.
    for _, _, _, _, name, binary in kkt["comp"]:
        key = bound_key(name)
        kind = key if key == "Emin" else key[0]
        if kind.startswith("pv"):
            group = pv
        elif kind in ("ch0", "ch1", "dis0", "dis1", "s0", "s1"):
            group = battery
        else:
            group = load
        first = patterns.setdefault((group, key), binary)
        if first is not binary:
            model.addConstr(binary == first)
            repeated.append(binary)
    return repeated


class StochasticPricing:
    """One price vector, with Q2 member KKT conditions repeated for each scenario."""

    def __init__(self, cases, outside, *, soft=False, settlement=True,
                 risk_weight=0, confidence=0.95, epsilon=None, add_risk=None, add_cap=None):
        self.cases = cases
        self.strict = settlement and not soft
        self.outside = outside
        self.weights = np.full(len(cases), 1 / len(cases))
        self.model = model = gp.Model("stochastic_pricing")
        model.Params.OutputFlag = 0
        self.x = model.addVars(HOURS, lb=PRICE_BOUNDS[0], ub=PRICE_BOUNDS[1], name="x")
        self.blocks = []
        self.slacks = []
        self.balance = None
        self.ir_gaps = []
        self.risk_weight, self.confidence = risk_weight, confidence
        self.epsilon = epsilon
        self.risk = None
        cids = [p.cid for p in cases[0].members]
        patterns, repeated = {}, []

        for s, case in enumerate(cases):
            members = [add_member_primal(model, p, f"{s},{p.cid}") for p in case.members]
            kkt = [add_member_kkt(model, v, self.x) for v in members]
            for p, k in zip(case.members, kkt):
                repeated.extend(share_patterns(model, p, k, patterns))
            block = meter(model, case, members, s)
            block["members"], block["kkt"] = members, kkt
            block["cost"] = block["grid_cost"] + gp.quicksum(v["own_cost"] for v in members)
            block["surplus"] = gp.quicksum(k["payment"] for k in kkt) - block["grid_cost"]
            self.blocks.append(block)

        def mean(expressions):
            return gp.quicksum(w * e for w, e in zip(self.weights, expressions))

        costs = [b["cost"] for b in self.blocks]
        objective = mean(costs)
        if settlement:
            surplus = mean(b["surplus"] for b in self.blocks)
            if soft:
                deficit = model.addVar(name="expected_deficit")
                excess = model.addVar(name="expected_surplus")
                surplus += deficit - excess
                self.slacks.extend((deficit, excess))
            self.balance = surplus
            model.addConstr(surplus == 0, name="expected_BB")

            for i, cid in enumerate(cids):
                gap = mean(b["kkt"][i]["D"] - rhs[i] for b, rhs in zip(self.blocks, outside))
                if soft:
                    slack = model.addVar(name=f"expected_IR_slack[{cid}]")
                    self.slacks.append(slack)
                    gap -= slack
                self.ir_gaps.append(gap)
                model.addConstr(gap <= 0, name=f"expected_IR[{cid}]")
        if risk_weight:
            self.risk = add_risk(model, costs, self.weights, confidence)
            objective += risk_weight * self.risk
        if epsilon is not None:
            add_cap(model, self.blocks, self.weights, epsilon)
        model.setObjective(objective + SOFT_WEIGHT * gp.quicksum(self.slacks), GRB.MINIMIZE)
        model.update()
        self.repeated_binaries = {var.index for var in repeated}

    def fixed_start(self, prices, time_limit, threads, repair=False):
        """Use a follower LP pattern to test prices or search nearby prices."""
        with self.model.copy() as trial:
            variables = trial.getVars()
            if not repair:
                for t, var in self.x.items():
                    variables[var.index].LB = variables[var.index].UB = float(prices[t])

            for case, block in zip(self.cases, self.blocks):
                _, _, active = fixed_response(case, prices, get_active=True)
                for kkt, bounds in zip(block["kkt"], active):
                    for _, _, _, _, name, binary in kkt["comp"]:
                        if binary.index not in self.repeated_binaries:
                            key = bound_key(name)
                            variables[binary.index].LB = variables[binary.index].UB = int(bounds[key])

            trial.Params.Threads = threads
            trial.Params.TimeLimit = time_limit
            trial.optimize()
            if trial.SolCount:
                return np.asarray(trial.getAttr("X")), trial.ObjVal
        return None

    def solve(self, prices, time_limit, threads, mip_gap, previous=None):
        """Solve the MILP and return the best available policy with solver diagnostics."""
        start = perf_counter()
        warm = None
        for price in prices:
            candidate = self.fixed_start(np.clip(price, *PRICE_BOUNDS), min(5, time_limit), threads)
            if candidate is not None and (warm is None or candidate[1] < warm[1]):
                warm = candidate
        if self.strict and previous is not None:
            candidate = self.fixed_start(np.clip(previous, *PRICE_BOUNDS), min(5, time_limit), threads, repair=True)
            if candidate is not None and (warm is None or candidate[1] < warm[1]):
                warm = candidate
        if warm is not None:
            self.model.setAttr("Start", self.model.getVars(), warm[0].tolist())
        self.model.Params.TimeLimit = time_limit
        self.model.Params.Threads = threads
        self.model.Params.MIPGap = mip_gap
        if self.strict and warm is None:
            self.model.Params.MIPFocus = 1
        self.model.optimize()
        model = self.model
        if model.SolCount and (warm is None or model.ObjVal <= warm[1] + TOL):
            solution, objective = np.asarray(model.getAttr("X")), model.ObjVal
            source = "solver"
        elif warm is not None:
            solution, objective = warm
            source = "warm_start"
        else:
            solution, objective, source = None, None, ""
        bound = model.ObjBound if np.isfinite(model.ObjBound) else None
        gap = None
        if objective is not None and bound is not None:
            gap = max(0, objective - bound) / max(abs(objective), 1e-10)
        details = dict(status=STATUS.get(model.Status, model.Status), source=source,
                       objective_DKK=objective, bound_DKK=bound, mip_gap=gap,
                       solver_seconds=model.Runtime, solve_and_start_seconds=perf_counter() - start,
                       variables=model.NumVars, binaries=model.NumBinVars, constraints=model.NumConstrs,
                       independent_binaries=model.NumBinVars - len(self.repeated_binaries))
        if solution is not None:
            details["settlement_slack_DKK"] = sum(solution[v.index] for v in self.slacks)
        return solution, details

    def results(self, solution, prices, objective):
        """Recompute the cost, feasibility and settlement of the leader's dispatch."""
        rows = []
        payment_error = meter_error = physical_error = complementarity = 0.0
        for case, block, outside in zip(self.cases, self.blocks, self.outside, strict=True):
            net = np.array([[value(solution, v["q"][t]) for t in HOURS] for v in block["members"]])
            own = np.array([[value(solution, v[key]) for key in ("pv_cost", "disutility")]
                            for v in block["members"]])
            paid = np.array([value(solution, k["payment"]) for k in block["kkt"]])
            row = metrics(case, net, own, prices, outside)
            rows.append(row)
            payment_error = max(
                payment_error, float(np.max(np.abs(paid - net @ prices))),
                abs(value(solution, block["grid_cost"]) - row["grid_cost_DKK"]),
            )
            imports = np.maximum(net.sum(axis=0), 0)
            for name, actual in (("import", imports), ("export", np.maximum(-net.sum(axis=0), 0)),
                                 ("excess", np.maximum(imports - case.cap, 0))):
                meter_error = max(meter_error, max(
                    abs(value(solution, block[name][t]) - actual[t]) for t in HOURS))
            physical_error = max(physical_error, *(member_residual(solution, v)
                                                   for v in block["members"]))
            complementarity = max(complementarity, max(
                abs(value(solution, slack) * value(solution, dual))
                for k in block["kkt"] for slack, dual, *_ in k["comp"]))
        settlement_error = 0.0
        if self.balance is not None:
            settlement_error = max(abs(value(solution, self.balance)),
                                   *(value(solution, gap) for gap in self.ir_gaps))
        if self.epsilon is not None and np.mean([row["cap_breach"] for row in rows]) > self.epsilon + TOL:
            raise RuntimeError("The fitted dispatch exceeds the daily chance target")
        objective_check = np.mean([row["cost_DKK"] for row in rows])
        objective_check += SOFT_WEIGHT * sum(value(solution, v) for v in self.slacks)
        tail_error = 0.0
        if self.risk is not None:
            modeled_tail = value(solution, self.risk)
            objective_check += self.risk_weight * modeled_tail
            empirical_tail = summary(rows, self.confidence, "fit")["fit_cvar_cost_DKK"]
            tail_error = max(0.0, empirical_tail - modeled_tail)
        checks = dict(payment_and_bill_residual_DKK=payment_error,
                      meter_residual_kW=meter_error, member_primal_residual=physical_error,
                      complementarity_residual=complementarity,
                      settlement_residual_DKK=settlement_error,
                      cvar_understatement_DKK=tail_error,
                      objective_residual_DKK=abs(objective_check - objective))
        if max(checks.values()) > 1e-3:
            raise RuntimeError(f"Dispatch or objective check failed: {checks}")
        return rows, checks


def member_residual(solution, member):
    """Check physical feasibility under the scenario parameters and one-hour steps."""
    p = member["p"]

    def series(name):
        return np.array([value(solution, member[name][t]) for t in HOURS])

    load, dp, dm = series("l"), series("dp"), series("dm")
    error = max(0.0, p.E_min - load.sum(), np.max(p.l_lo - load), np.max(load - p.l_hi),
                np.max(np.abs(load - dp + dm - p.l_ref)), -dp.min(), -dm.min())
    for t, pv in member["pv"].items():
        power = value(solution, pv)
        error = max(error, -power, power - p.pv_max[t])
    if p.has_bat:
        soc, charge, discharge = series("soc"), series("ch"), series("dis")
        steps = soc - np.r_[p.S_init, soc[:-1]]
        error = max(error, abs(soc[-1] - p.S_init), -soc.min(), soc.max() - p.S_max,
                    -charge.min(), charge.max() - p.P_ch, -discharge.min(),
                    discharge.max() - p.P_dis, np.max(np.abs(
                        steps - p.eta_ch * charge + discharge / p.eta_dis)))
    return float(error)


def metrics(case, net, own, prices, outside):
    """Calculate physical costs, cap exceedance, and settlement at a fixed dispatch."""
    total_net = net.sum(axis=0)
    imports, exports = np.maximum(total_net, 0), np.maximum(-total_net, 0)
    excess = np.maximum(imports - case.cap, 0)
    energy = float(case.p @ total_net)
    tariff = (1 - case.beta) * (case.tau_imp * imports.sum() + case.tau_exp * exports.sum())
    penalty = case.alpha * excess.sum()
    grid_cost = energy + tariff + penalty
    payments = net @ prices
    surplus = payments.sum() - grid_cost
    ir_gap = payments + own.sum(axis=1) - outside
    return dict(cost_DKK=grid_cost + own.sum(), grid_cost_DKK=grid_cost,
                energy_DKK=energy, tariff_DKK=tariff, penalty_DKK=penalty,
                own_cost_DKK=own.sum(), pv_cost_DKK=own[:, 0].sum(),
                disutility_DKK=own[:, 1].sum(), peak_import_kW=imports.max(),
                cap_breach=bool(excess.max() > TOL), excess_kWh=excess.sum(),
                surplus_DKK=surplus, budget_breach=bool(abs(surplus) > TOL),
                ir_breach_fraction=float(np.mean(ir_gap > TOL)),
                ir_shortfall_DKK=np.maximum(ir_gap, 0).sum(),
                **{f"ir_gap_{p.cid}_DKK": gap for p, gap in zip(case.members, ir_gap)})


def replay(cases, outside, prices, targets=None):
    """Evaluate one unchanged policy with independent responses on each joint day."""
    rows = []
    for case, reference in zip(cases, outside, strict=True):
        net, own, _ = fixed_response(case, prices, targets=targets)
        rows.append(metrics(case, net, own, prices, reference))
    return rows


def summary(rows, confidence, prefix):
    """Summarize costs, upper-tail risk, and constraint breaches for a sample."""
    frame = pd.DataFrame(rows)
    costs = np.sort(frame["cost_DKK"].to_numpy())[::-1]
    mass = len(costs) * (1 - confidence)
    tail = np.clip(mass - np.arange(len(costs)), 0, 1)
    stats = {
        "mean_cost_DKK": costs.mean(), "p95_cost_DKK": np.quantile(costs, 0.95),
        "cvar_cost_DKK": tail @ costs / mass, "worst_cost_DKK": costs[0],
        "cap_breach_rate": frame["cap_breach"].mean(), "mean_excess_kWh": frame["excess_kWh"].mean(),
        "mean_surplus_DKK": frame["surplus_DKK"].mean(),
        "mean_abs_surplus_DKK": frame["surplus_DKK"].abs().mean(),
        "budget_breach_rate": frame["budget_breach"].mean(),
        "ir_breach_fraction": frame["ir_breach_fraction"].mean(),
        "mean_ir_shortfall_DKK": frame["ir_shortfall_DKK"].mean(),
        "max_expected_ir_gap_DKK": frame.filter(regex=r"^ir_gap_").mean().max(),
    }
    return {f"{prefix}_{name}": val for name, val in stats.items()}


def central_prices(case):
    """Use Q2's community LP to get candidate prices in DKK/kWh."""
    central = CommunityModel(case, "C").solve()
    with central.m:
        if central.status != "optimal":
            raise RuntimeError(f"Central benchmark returned {central.status}")
        return central.lam().copy()


def validate(base, outside, threads):
    """Compare C and Q2's fixed dispatch with Q3 at the same deterministic prices."""
    central = CommunityModel(base, "C").solve()
    with central.m:
        if central.status != "optimal":
            raise RuntimeError(f"Central benchmark returned {central.status}")
        x, central_cost = central.lam(), central.obj
        if np.any((x < PRICE_BOUNDS[0] - TOL) | (x > PRICE_BOUNDS[1] + TOL)):
            raise RuntimeError("Central dual prices fall outside the Q2 price bounds")
        q2 = PricingModel(base, fix_x=x)
        with q2.m:
            q2.m.Params.Threads = threads
            q2.fix_dispatch(central.dispatch()).solve(time_limit=10)
            if not q2.feasible or not np.isclose(q2.obj, central_cost, rtol=0, atol=1e-4):
                raise RuntimeError(f"Q2 fixed-dispatch validation returned {q2.status}")
            q2_cost = q2.obj
    q3 = StochasticPricing([base], [outside], settlement=False)
    with q3.model:
        result = q3.fixed_start(x, 10, threads)
        if result is None or not np.isclose(q2_cost, result[1], rtol=0, atol=1e-4):
            raise RuntimeError("The deterministic Q3 check did not match Q2")
        rows, checks = q3.results(result[0], x, result[1])
        independently = replay([base], [outside], x)[0]
        follower_error = max(abs(rows[0][key] - independently[key])
                             for key in rows[0] if key.startswith("ir_gap_"))
        if follower_error > 1e-3:
            raise RuntimeError("Deterministic check found a nonoptimal member response")
        return dict(members=len(base.members), C_cost_DKK=central_cost, Q2_cost_DKK=q2_cost,
                    Q3_cost_DKK=result[1], follower_residual_DKK=follower_error, **checks)


def save_draw(draw):
    """Keep the official draw identifiers and exponents needed to reproduce a day."""
    return dict(id=draw["id"], theta=draw["theta"], probability=draw["probability"],
                index={q: {cid: draw["index"][q, cid] for cid in draws}
                       for q, draws in draw["theta"].items()})


def result_path(path):
    """Keep generated files within Question 3's results folder."""
    root = RESULTS.resolve()
    if not root.is_relative_to(HERE):
        raise ValueError("The results folder must be inside Question 3.")
    destination = (root / path).resolve()
    if destination == root or not destination.is_relative_to(root):
        raise ValueError("Choose a destination inside Question 3/results.")
    return destination


def scenario_data(community, base, n, seed, *, uncertain=True):
    raw = community.raw
    app, _ = sg.day_data(raw["appliance_params"], raw["bus_params"], raw["weekly_profiles"], base.day)
    params = raw["params"]
    rules = sg.load_json("preference_uncertainty_params.json")
    draws = sg.draw_preference_scenarios(app, params, rules, max(2, n) if uncertain else 1, seed)[:n]
    spec = sg.rules_to_spec(rules, [member.cid for member in base.members])
    cases = []
    for s, draw in enumerate(draws):
        draw["probability"] = 1 / n
        case = scenario_case(base, draw)
        for nominal, member in zip(base.members, case.members, strict=True):
            theta = draw["theta"]["profile"][member.cid]
            rule = spec["profile"][member.cid]
            ref = nominal.L_max * (nominal.l_ref / nominal.L_max) ** theta
            if (not rule.lo <= theta <= rule.hi or draw["theta"]["cL"][member.cid] != 1
                    or draw["index"]["profile", member.cid] != s
                    or not np.allclose(member.l_ref, ref, rtol=0, atol=TOL)
                    or not np.isclose(member.E_min, ref.sum(), rtol=0, atol=TOL)
                    or np.any(member.l_ref < member.l_lo - TOL)
                    or np.any(member.l_ref > member.l_hi + TOL)
                    or member.cL != nominal.cL):
                raise RuntimeError(f"Invalid preference draw {s} for {member.cid}")
        cases.append(case)
    return draws, cases


def q2_budget_handoff(base, outside, limit, threads):
    """Recreate Q2's budget-balanced price test at C's dispatch with a solve limit."""
    central = CommunityModel(base, "C")
    with central.m:
        central.solve()
        if central.status != "optimal":
            raise RuntimeError(f"Central benchmark returned {central.status}")
        pricing = PricingModel(base, bb="eq", reg=1e-3)
        with pricing.m:
            pricing.m.Params.Threads = threads
            pricing.fix_dispatch(central.dispatch()).solve(time_limit=limit)
            info = dict(status=pricing.status, runtime_seconds=pricing.runtime)
            if not pricing.feasible:
                return None, None, info
            prices = pricing.prices().loc[list(HOURS), "x"].to_numpy()
            net = np.array([central.net(p.cid) for p in base.members])
            own = np.array([[central.ev(central.mem[p.cid][key]) for key in ("pv_cost", "disutility")]
                            for p in base.members])
            row = metrics(base, net, own, prices, outside)
            checks = pricing.checks()
            if abs(row["surplus_DKK"]) > 1e-3 or checks["strong_duality_residual_DKK"] > 1e-3:
                raise RuntimeError("The fixed-dispatch Q2 handoff failed its payment or budget check.")
            return prices, row, {**info, **checks}


def run_study(kind, extension=None, fit_guides=None):
    """Fit the selected variant and write its prices, scenario outcomes, and solver status."""
    parser = argparse.ArgumentParser(description=f"Question 3 {kind} pricing study")
    parser.add_argument("--day", choices=[f"d{i}" for i in range(1, 8)], default="d1")
    parser.add_argument("--counts", type=int, nargs="+", default=[5, 10] if kind == "expected" else [10])
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument("--reference", choices=("I", "R", "best"), default="I")
    parser.add_argument("--soft", action="store_true", help="Penalize expected BB and IR slack at 10 DKK per DKK.")
    parser.add_argument("--time-limit", type=float, default=60, help="MILP time in seconds per policy.")
    parser.add_argument("--mip-gap", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--output", type=Path, help="Destination relative to Question 3/results.")
    parser.add_argument("--quick", action="store_true", help="Run the separate two-member smoke test.")
    if kind == "expected":
        parser.add_argument("--q2-handoff", action="store_true",
                            help="Also test Q2's budget-balanced price at C's fixed dispatch.")
    if kind == "cvar":
        parser.add_argument("--risk-weights", type=float, nargs="+", default=[0, 0.25, 1])
    if kind == "chance":
        parser.add_argument("--epsilons", type=float, nargs="+", default=[0, 0.1, 0.2, 0.3])
        parser.add_argument("--tie-guide", action="store_true", help="Also test day-ahead schedule guides for tied responses.")
    args = parser.parse_args()
    if args.quick:
        args.counts, args.test_count, args.soft = ([1, 2] if kind == "expected" else [2]), 3, True
        args.threads, args.time_limit = 2, 3.0
        if kind == "cvar":
            args.risk_weights = [0, 1]
        if kind == "chance":
            args.epsilons = [0, 0.5]
    if min(args.counts) < 1 or (not args.quick and args.test_count < 100):
        parser.error("Use positive training counts and at least 100 test scenarios for the full study.")
    if not (0 < args.time_limit < np.inf and args.threads > 0 and 0 <= args.mip_gap < 1
            and 0 < args.confidence < 1):
        parser.error("Check the time limit, thread count, MIP gap and confidence.")
    if kind == "cvar" and any(not 0 <= w < np.inf for w in args.risk_weights):
        parser.error("Risk weights must be finite and nonnegative.")
    if kind == "chance" and any(not 0 <= e < 1 for e in args.epsilons):
        parser.error("Epsilons must be in [0, 1).")

    use_guides = kind == "chance" and args.tie_guide
    suffix = "_guide" if use_guides else ""
    folder = Path("quick") if args.quick else Path(f"q3_{args.day}")
    default = folder / f"{kind}_{'soft' if args.soft else 'strict'}{suffix}"
    try:
        output = result_path(args.output or default)
        if (output.is_relative_to(RESULTS / "quick")) != args.quick:
            raise ValueError("Keep quick runs in results/quick and full runs in a separate folder.")
    except ValueError as exc:
        parser.error(str(exc))

    community = load_community(day=args.day)
    base = make_case(community)
    validation = {}
    if kind == "expected":
        _, [nominal] = scenario_data(community, base, 1, TRAIN_SEED, uncertain=False)
        for p, q in zip(base.members, nominal.members, strict=True):
            if (abs(p.E_min - q.E_min) > TOL or not np.allclose(p.l_lo, q.l_lo, rtol=0, atol=TOL)
                    or not np.allclose(p.l_hi, q.l_hi, rtol=0, atol=TOL)):
                raise RuntimeError("The one-scenario limit does not reproduce the nominal inputs.")
        validation = validate(nominal, outside_costs(nominal, args.reference), args.threads)
        print(f"Deterministic limit ({validation['members']} members): "
              f"C, Q2 and Q3 = {validation['Q3_cost_DKK']:.4f} DKK", flush=True)
    if args.quick:
        selected = [base.member(cid) for cid in ("C1", "C4_PVB")]
        share = sum(p.kappa for p in selected)
        members = [replace(p, kappa=p.kappa / share) for p in selected]
        base = replace(base, members=members, cap=base.cap * share)
        print("Quick validation: 2 members, 2 training draws, 3 holdout draws.", flush=True)

    size = max(args.counts)
    train_draws, train = scenario_data(community, base, size, TRAIN_SEED)
    test_draws, test = scenario_data(community, base, args.test_count, TEST_SEED)
    base_outside = outside_costs(base, args.reference)
    train_outside = [outside_costs(case, args.reference) for case in train]
    test_outside = [outside_costs(case, args.reference) for case in test]
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).is_symlink() for name in
           ("summary.csv", "prices.csv", "scenario_results.csv", "scenarios.json", "tie_schedules.csv")):
        raise RuntimeError("Use regular output files in the result directory.")
    inputs = sorted((ROOT / "data").glob("*.json")) + sorted((ROOT / "src").glob("*.py"))
    metadata = dict(options={k: v for k, v in vars(args).items() if k != "output"},
                    members=[p.cid for p in base.members], cap_kW=base.cap.tolist(),
                    input_sha256={p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
                                  for p in inputs},
                    gurobi_version=list(gp.gurobi.version()), training_seed=TRAIN_SEED,
                    test_seed=TEST_SEED, training=[save_draw(d) for d in train_draws],
                    test=[save_draw(d) for d in test_draws], complete=False)
    if validation:
        metadata["deterministic_check"] = validation
    (output / "scenarios.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    policies = [("DP", 0, None)] if kind == "expected" else []
    for n in sorted(set(args.counts)):
        if kind == "expected":
            policies.append((f"E_n{n}", n, None))
        elif kind == "cvar":
            policies.extend((f"CVaR_n{n}_w{w:g}", n, w) for w in dict.fromkeys(args.risk_weights))
        else:
            policies.extend((f"CC_n{n}_eps{e:g}", n, e) for e in dict.fromkeys(args.epsilons))

    reports, price_rows, sample_rows = [], [], []
    if kind == "expected" and args.q2_handoff:
        prices, fitted, info = q2_budget_handoff(base, base_outside, args.time_limit, args.threads)
        metadata["q2_handoff"] = info
        handoff = dict(policy="Q2_BB", n=1, settlement="Q2 exact BB", reference=args.reference,
                       status=info["status"], source="Q2_fixed_C_dispatch",
                       solver_seconds=info["runtime_seconds"])
        if prices is not None:
            for sample, rows in (("fit", [fitted]), ("train_replay", replay(train, train_outside, prices)),
                                 ("test", replay(test, test_outside, prices))):
                handoff.update(summary(rows, args.confidence, sample))
                sample_rows.extend(dict(policy="Q2_BB", sample=sample,
                                        scenario="expected" if sample == "fit" else s, **row)
                                   for s, row in enumerate(rows))
            price_rows.extend(dict(policy="Q2_BB", hour=t, price_DKK_per_kWh=prices[t]) for t in HOURS)
        reports.append(handoff)
        print(f"Q2_BB: {info['status']} ({'incumbent' if prices is not None else 'no incumbent'})", flush=True)
    base_prices = central_prices(base)
    high_prices = {}
    replay_cache = {}
    guides, guide_test, guide_rows = {}, {}, []
    previous = None
    for label, n, tuning in policies:
        fit = train[:n] if n else [base]
        reference = train_outside[:n] if n else [base_outside]
        if n and n not in high_prices:
            highest = max(fit, key=lambda case: sum(p.E_min for p in case.members))
            high_prices[n] = central_prices(highest)
        candidates = [base_prices, high_prices[n]] if n else [base_prices]
        if kind == "chance":
            candidates.reverse()
        if previous is not None:
            candidates.insert(0, previous)
        building = perf_counter()
        pricing = StochasticPricing(
            fit, reference, soft=args.soft, confidence=args.confidence,
            risk_weight=tuning if kind == "cvar" else 0,
            epsilon=tuning if kind == "chance" else None,
            add_risk=extension if kind == "cvar" else None,
            add_cap=extension if kind == "chance" else None,
        )
        build_seconds = perf_counter() - building
        with pricing.model:
            solution, details = pricing.solve(candidates, args.time_limit, args.threads, args.mip_gap, previous)
            row = dict(policy=label, n=len(fit), settlement="soft" if args.soft else "strict",
                       reference=args.reference, risk_weight=tuning if kind == "cvar" else 0,
                       epsilon=tuning if kind == "chance" else None, build_seconds=build_seconds, **details)
            if solution is not None:
                prices = np.array([solution[pricing.x[t].index] for t in HOURS])
                previous = prices
                planned, checks = pricing.results(solution, prices, details["objective_DKK"])
                row.update(checks)
                key = tuple(prices)
                if key not in replay_cache:
                    replay_cache[key] = (replay(train, train_outside, prices), replay(test, test_outside, prices))
                train_replay, test_replay = replay_cache[key]
                fit_replay = train_replay[:n] if n else replay(fit, reference, prices)
                gaps = [f"ir_gap_{p.cid}_DKK" for p in base.members]
                follower_gap = max(abs(a[cid] - b[cid]) for a, b in zip(planned, fit_replay) for cid in gaps)
                row["max_follower_gap_DKK"] = follower_gap
                if follower_gap > 1e-3:
                    raise RuntimeError(f"Fixed-price follower gap {follower_gap:.5g} DKK")
                for sample, rows in (("fit", planned), ("train_replay", train_replay[:n or size]),
                                     ("test", test_replay)):
                    row.update(summary(rows, args.confidence, sample))
                    for s, metrics_row in enumerate(rows):
                        sample_rows.append(dict(policy=label, sample=sample,
                                                scenario="expected" if sample == "fit" and not n else s,
                                                **metrics_row))
                price_rows.extend(dict(policy=label, hour=t, price_DKK_per_kWh=prices[t]) for t in HOURS)
        reports.append(row)
        print(f"{label}: {details['status']} ({'incumbent' if solution is not None else 'no incumbent'})", flush=True)
        if use_guides:
            if n not in guides:
                guides[n] = fit_guides(fit, reference, args.epsilons, args.soft)
            guide_label = f"{label}_guided"
            guide_info = dict(policy=guide_label, n=n, settlement=row["settlement"],
                              reference=args.reference, epsilon=tuning, source="schedule_guide",
                              status="no_training_guide")
            if tuning in guides[n]:
                reserve, x, targets, guided_train, slack = guides[n][tuning]
                guide_info.update(status="training_feasible", reserve_kW=reserve, settlement_slack_DKK=slack)
                if (n, reserve) not in guide_test:
                    guide_test[n, reserve] = replay(test, test_outside, x, targets)
                for sample, rows in (("train_replay", guided_train), ("test", guide_test[n, reserve])):
                    guide_info.update(summary(rows, args.confidence, sample))
                    sample_rows.extend(dict(policy=guide_label, sample=sample, scenario=s, **data)
                                       for s, data in enumerate(rows))
                guide_info["objective_DKK"] = guide_info["train_replay_mean_cost_DKK"] + SOFT_WEIGHT * slack
                price_rows.extend(dict(policy=guide_label, hour=t, price_DKK_per_kWh=x[t]) for t in HOURS)
                guide_rows.extend(dict(policy=guide_label, member=p.cid, hour=t, target_net_kW=target[t])
                                  for p, target in zip(base.members, targets) for t in HOURS)
            reports.append(guide_info)
            print(f"{guide_label}: {guide_info['status']}", flush=True)
        pd.DataFrame(reports).to_csv(output / "summary.csv", index=False)
        pd.DataFrame(price_rows, columns=["policy", "hour", "price_DKK_per_kWh"]).to_csv(
            output / "prices.csv", index=False)
        if sample_rows:
            pd.DataFrame(sample_rows).to_csv(output / "scenario_results.csv", index=False)
        else:
            pd.DataFrame(columns=["policy", "sample", "scenario", "cost_DKK", "cap_breach"]).to_csv(
                output / "scenario_results.csv", index=False)
        if use_guides:
            pd.DataFrame(guide_rows, columns=["policy", "member", "hour", "target_net_kW"]).to_csv(
                output / "tie_schedules.csv", index=False)
    missing = {label for label, _, _ in policies} - {row["policy"] for row in price_rows}
    metadata["policies_without_incumbent"] = sorted(missing)
    metadata["complete"] = True
    (output / "scenarios.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Results saved in", output)
    if args.quick and missing:
        raise RuntimeError(f"Quick validation did not produce policies: {', '.join(sorted(missing))}")


if __name__ == "__main__":
    run_study("expected")
