"""Member variables and constraints used by the community and pricing models."""
from __future__ import annotations

from dataclasses import dataclass

import gurobipy as gp
import numpy as np
from gurobipy import GRB

HOURS = range(24)
EPS = 1e-9


@dataclass
class MemberParams:
    """Data for one member for one day."""

    cid: str
    archetype: str
    cL: float
    l_ref: np.ndarray
    l_lo: np.ndarray
    l_hi: np.ndarray
    E_min: float
    pv_max: np.ndarray
    c_pv: float
    has_bat: bool
    S_max: float = 0.0
    P_ch: float = 0.0
    P_dis: float = 0.0
    eta_ch: float = 1.0
    eta_dis: float = 1.0
    S_init: float = 0.0
    kappa: float = 0.0
    L_max: float = 3.0
    Delta: float = 1.0

    @property
    def has_pv(self) -> bool:
        return bool(self.pv_max.max() > EPS)


# Convert the data loader's member record to the values used by the models.
def params_from_inputdata(member, kappa: float = 0.0) -> MemberParams:
    return MemberParams(
        cid=member.consumer_id,
        archetype=member.archetype,
        cL=float(member.linear_disutility),
        l_ref=np.asarray(member.reference_load, dtype=float),
        l_lo=np.asarray(member.load_lower_kWh, dtype=float),
        l_hi=np.asarray(member.load_upper_kWh, dtype=float),
        E_min=float(member.min_daily_energy_kWh),
        pv_max=np.asarray(member.pv_available, dtype=float),
        c_pv=float(member.pv_marginal_cost),
        has_bat=member.battery_capacity_kWh is not None,
        S_max=member.battery_capacity_kWh or 0.0,
        P_ch=member.battery_max_charge_kW or 0.0,
        P_dis=member.battery_max_discharge_kW or 0.0,
        eta_ch=member.battery_charging_efficiency or 1.0,
        eta_dis=member.battery_discharging_efficiency or 1.0,
        S_init=member.battery_initial_soc_kWh or 0.0,
        kappa=kappa,
        L_max=float(member.load_max_kWh),
        Delta=float(member.max_hourly_deviation_kWh),
    )


# Add the member's operating decisions and physical constraints.
def add_member_primal(model: gp.Model, p: MemberParams, tag: str, end_soc: str = "equal") -> dict:
    v = {"p": p, "tag": tag}
    v["l"] = model.addVars(HOURS, lb=p.l_lo.tolist(), ub=p.l_hi.tolist(), name=f"l[{tag}]")
    v["dp"] = model.addVars(HOURS, lb=0.0, name=f"dp[{tag}]")
    v["dm"] = model.addVars(HOURS, lb=0.0, name=f"dm[{tag}]")
    v["dev"] = model.addConstrs(
        (v["l"][t] - v["dp"][t] + v["dm"][t] == p.l_ref[t] for t in HOURS),
        name=f"dev[{tag}]",
    )
    v["min_energy"] = model.addConstr(v["l"].sum() >= p.E_min, name=f"Emin[{tag}]")

    v["pv_hours"] = [t for t in HOURS if p.pv_max[t] > EPS]
    v["pv"] = model.addVars(
        v["pv_hours"],
        lb=0.0,
        ub=[p.pv_max[t] for t in v["pv_hours"]],
        name=f"pv[{tag}]",
    )
    pv = {t: v["pv"][t] if t in v["pv"] else 0.0 for t in HOURS}

    if p.has_bat:
        v["ch"] = model.addVars(HOURS, lb=0.0, ub=p.P_ch, name=f"ch[{tag}]")
        v["dis"] = model.addVars(HOURS, lb=0.0, ub=p.P_dis, name=f"dis[{tag}]")
        v["soc"] = model.addVars(HOURS, lb=0.0, ub=p.S_max, name=f"soc[{tag}]")
        v["soc_balance"] = model.addConstrs(
            (
                v["soc"][t]
                - (v["soc"][t - 1] if t > 0 else p.S_init)
                - p.eta_ch * v["ch"][t]
                + v["dis"][t] / p.eta_dis
                == 0
                for t in HOURS
            ),
            name=f"socbal[{tag}]",
        )
        if end_soc == "equal":
            v["soc_end"] = model.addConstr(v["soc"][23] == p.S_init, name=f"socend[{tag}]")
        battery = {t: v["ch"][t] - v["dis"][t] for t in HOURS}
    else:
        battery = {t: 0.0 for t in HOURS}

    v["end_soc"] = end_soc
    v["q"] = {t: v["l"][t] + battery[t] - pv[t] for t in HOURS}
    v["pv_cost"] = p.c_pv * gp.quicksum(pv[t] for t in HOURS)
    v["disutility"] = p.cL * (v["dp"].sum() + v["dm"].sum())
    v["own_cost"] = v["pv_cost"] + v["disutility"]
    return v


# Add the KKT conditions for one member's best response to the posted price.
def add_member_kkt(model: gp.Model, v: dict, price: dict, M_D: float = 100.0) -> dict:
    p = v["p"]
    tag = v["tag"]
    k = {"comp": []}

    # Create dual variables for the load constraints.
    k["nu"] = model.addVars(HOURS, lb=-M_D, ub=M_D, name=f"nu[{tag}]")
    k["muE"] = model.addVar(lb=0.0, ub=M_D, name=f"muE[{tag}]")
    for name in ("mlo", "mhi", "mdp", "mdm"):
        k[name] = model.addVars(HOURS, lb=0.0, ub=M_D, name=f"{name}[{tag}]")

    # Enforce stationarity and complementary slackness for the load decisions.
    for t in HOURS:
        model.addConstr(
            price[t] - k["nu"][t] - k["muE"] - k["mlo"][t] + k["mhi"][t] == 0,
            name=f"st_l[{tag},{t}]",
        )
        model.addConstr(p.cL + k["nu"][t] - k["mdp"][t] == 0, name=f"st_dp[{tag},{t}]")
        model.addConstr(p.cL - k["nu"][t] - k["mdm"][t] == 0, name=f"st_dm[{tag},{t}]")
        load_range = p.l_hi[t] - p.l_lo[t]
        add_complementarity(model, v["l"][t] - p.l_lo[t], k["mlo"][t], load_range, M_D, f"llo[{tag},{t}]", k["comp"])
        add_complementarity(model, p.l_hi[t] - v["l"][t], k["mhi"][t], load_range, M_D, f"lhi[{tag},{t}]", k["comp"])
        add_complementarity(model, v["dp"][t], k["mdp"][t], load_range, 2 * p.cL, f"dp[{tag},{t}]", k["comp"])
        add_complementarity(model, v["dm"][t], k["mdm"][t], load_range, 2 * p.cL, f"dm[{tag},{t}]", k["comp"])

    add_complementarity(
        model,
        v["l"].sum() - p.E_min,
        k["muE"],
        float(p.l_hi.sum() - p.E_min) + 1.0,
        M_D,
        f"Emin[{tag}]",
        k["comp"],
    )
    dual_cost = gp.quicksum(
        p.l_ref[t] * k["nu"][t]
        + p.l_lo[t] * k["mlo"][t]
        - p.l_hi[t] * k["mhi"][t]
        for t in HOURS
    ) + p.E_min * k["muE"]

    # Add the KKT conditions for available solar power.
    if v["pv_hours"]:
        pv_low = model.addVars(v["pv_hours"], lb=0.0, ub=M_D, name=f"mpv0[{tag}]")
        pv_high = model.addVars(v["pv_hours"], lb=0.0, ub=M_D, name=f"mpv1[{tag}]")
        for t in v["pv_hours"]:
            model.addConstr(p.c_pv - price[t] - pv_low[t] + pv_high[t] == 0, name=f"st_pv[{tag},{t}]")
            add_complementarity(model, v["pv"][t], pv_low[t], p.pv_max[t], M_D, f"pv0[{tag},{t}]", k["comp"])
            add_complementarity(
                model, p.pv_max[t] - v["pv"][t], pv_high[t], p.pv_max[t], M_D, f"pv1[{tag},{t}]", k["comp"]
            )
        dual_cost -= gp.quicksum(p.pv_max[t] * pv_high[t] for t in v["pv_hours"])
        k["mpv0"], k["mpv1"] = pv_low, pv_high

    # Add the KKT conditions for battery charge, discharge, and state of charge.
    if p.has_bat:
        k["sig"] = model.addVars(HOURS, lb=-M_D, ub=M_D, name=f"sig[{tag}]")
        for name in ("mch0", "mch1", "mdis0", "mdis1", "ms0", "ms1"):
            k[name] = model.addVars(HOURS, lb=0.0, ub=M_D, name=f"{name}[{tag}]")
        if v["end_soc"] == "equal":
            k["sigE"] = model.addVar(lb=-M_D, ub=M_D, name=f"sigE[{tag}]")
        else:
            k["sigE"] = None

        for t in HOURS:
            model.addConstr(
                price[t] + p.eta_ch * k["sig"][t] - k["mch0"][t] + k["mch1"][t] == 0,
                name=f"st_ch[{tag},{t}]",
            )
            model.addConstr(
                -price[t] - k["sig"][t] / p.eta_dis - k["mdis0"][t] + k["mdis1"][t] == 0,
                name=f"st_dis[{tag},{t}]",
            )
            next_sig = k["sig"][t + 1] if t < 23 else (-k["sigE"] if k["sigE"] is not None else 0.0)
            model.addConstr(
                -k["sig"][t] + next_sig - k["ms0"][t] + k["ms1"][t] == 0,
                name=f"st_soc[{tag},{t}]",
            )
            add_complementarity(model, v["ch"][t], k["mch0"][t], p.P_ch, M_D, f"ch0[{tag},{t}]", k["comp"])
            add_complementarity(
                model, p.P_ch - v["ch"][t], k["mch1"][t], p.P_ch, M_D, f"ch1[{tag},{t}]", k["comp"]
            )
            add_complementarity(model, v["dis"][t], k["mdis0"][t], p.P_dis, M_D, f"dis0[{tag},{t}]", k["comp"])
            add_complementarity(
                model, p.P_dis - v["dis"][t], k["mdis1"][t], p.P_dis, M_D, f"dis1[{tag},{t}]", k["comp"]
            )
            add_complementarity(model, v["soc"][t], k["ms0"][t], p.S_max, M_D, f"s0[{tag},{t}]", k["comp"])
            add_complementarity(
                model, p.S_max - v["soc"][t], k["ms1"][t], p.S_max, M_D, f"s1[{tag},{t}]", k["comp"]
            )

        dual_cost += p.S_init * k["sig"][0]
        dual_cost -= gp.quicksum(
            p.P_ch * k["mch1"][t] + p.P_dis * k["mdis1"][t] + p.S_max * k["ms1"][t]
            for t in HOURS
        )
        if k["sigE"] is not None:
            dual_cost += p.S_init * k["sigE"]

    # Strong duality gives a linear expression for the member's payment.
    k["D"] = dual_cost
    k["payment"] = dual_cost - v["own_cost"]
    return k


# Use one binary variable to enforce complementary slackness.
def add_complementarity(model, slack, dual, M_P: float, M_D: float, name: str, store: list) -> None:
    z = model.addVar(vtype=GRB.BINARY, name=f"z_{name}")
    model.addConstr(slack <= M_P * (1 - z), name=f"cP_{name}")
    model.addConstr(dual <= M_D * z, name=f"cD_{name}")
    store.append((slack, dual, M_P, M_D, name, z))
