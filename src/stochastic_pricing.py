"""Stochastic pricing models and policy evaluation for Question 3."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

from .community_models import CommunityModel
from .member_models import HOURS, add_member_kkt, add_member_primal
from .pricing_models import PricingModel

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


def add_cvar(model, costs, weights, confidence):
    """Return the linear CVaR expression for scenario costs in DKK."""
    threshold = model.addVar(lb=-GRB.INFINITY, name="cvar_threshold")
    excess = model.addVars(len(costs), name="cvar_excess")
    for s, cost in enumerate(costs):
        model.addConstr(excess[s] >= cost - threshold, name=f"cvar_tail[{s}]")
    return threshold + gp.quicksum(w * excess[s] for s, w in enumerate(weights)) / (1 - confidence)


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


class StochasticPricing:
    """One price vector, with Q2 member KKT conditions repeated for each scenario."""

    def __init__(self, cases, outside, *, soft=False, settlement=True,
                 risk_weight=0, confidence=0.95, epsilon=None):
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
            self.risk = add_cvar(model, costs, self.weights, confidence)
            objective += risk_weight * self.risk
        if epsilon is not None:
            add_chance(model, self.blocks, self.weights, epsilon)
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
            trial.Params.TimeLimit = GRB.INFINITY if time_limit is None else time_limit
            trial.optimize()
            if trial.SolCount:
                return np.asarray(trial.getAttr("X")), trial.ObjVal
        return None

    def solve(self, prices, time_limit, threads, mip_gap, previous=None):
        """Solve the MILP and return the best available policy with solver diagnostics."""
        start = perf_counter()
        warm = None
        start_time_limit = None if time_limit is None else min(5, time_limit)
        for price in prices:
            candidate = self.fixed_start(np.clip(price, *PRICE_BOUNDS), start_time_limit, threads)
            if candidate is not None and (warm is None or candidate[1] < warm[1]):
                warm = candidate
        if self.strict and previous is not None:
            candidate = self.fixed_start(np.clip(previous, *PRICE_BOUNDS), start_time_limit, threads, repair=True)
            if candidate is not None and (warm is None or candidate[1] < warm[1]):
                warm = candidate
        if warm is not None:
            self.model.setAttr("Start", self.model.getVars(), warm[0].tolist())
        self.model.Params.TimeLimit = GRB.INFINITY if time_limit is None else time_limit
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


def validate(base, outside, threads, *, time_limit=10):
    """Check all three formulations in the one-scenario limit at C's dual prices."""
    central = CommunityModel(base, "C").solve()
    with central.m:
        if central.status != "optimal":
            raise RuntimeError(f"Central benchmark returned {central.status}")
        x, central_cost = central.lam().copy(), central.obj
        if np.any((x < PRICE_BOUNDS[0] - TOL) | (x > PRICE_BOUNDS[1] + TOL)):
            raise RuntimeError("Central dual prices fall outside the Q2 price bounds")
        q2 = PricingModel(base, fix_x=x)
        with q2.m:
            q2.m.Params.Threads = threads
            q2.fix_dispatch(central.dispatch()).solve(time_limit=time_limit)
            if not q2.feasible or not np.isclose(q2.obj, central_cost, rtol=0, atol=1e-4):
                raise RuntimeError(f"Q2 fixed-dispatch validation returned {q2.status}")
            q2_cost = q2.obj

    independently = replay([base], [outside], x)[0]
    checks = {}
    for kind, risk_weight, epsilon in (("expected", 0, None), ("cvar", 1, None), ("chance", 0, 0)):
        q3 = StochasticPricing(
            [base], [outside], settlement=False, risk_weight=risk_weight, epsilon=epsilon,
        )
        with q3.model:
            result = q3.fixed_start(x, time_limit, threads)
            # For a single day, CVaR equals that day's cost. C's d1 dispatch meets the cap.
            target = q2_cost * (1 + risk_weight)
            if result is None or not np.isclose(target, result[1], rtol=0, atol=1e-4):
                raise RuntimeError(f"The deterministic Q3 {kind} check did not match Q2")
            rows, residuals = q3.results(result[0], x, result[1])
            follower_error = max(abs(rows[0][key] - independently[key])
                                 for key in rows[0] if key.startswith("ir_gap_"))
            if follower_error > 1e-3:
                raise RuntimeError(f"The deterministic Q3 {kind} check found a nonoptimal response")
            checks[kind] = dict(objective_DKK=result[1], cost_DKK=rows[0]["cost_DKK"],
                                follower_residual_DKK=follower_error, **residuals)
    return dict(members=len(base.members), C_cost_DKK=central_cost, Q2_cost_DKK=q2_cost,
                Q3_cost_DKK=checks["expected"]["cost_DKK"], formulations=checks)
