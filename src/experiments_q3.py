"""Run the Question 3 scenario count, risk and cap-reliability studies."""
from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import gurobipy as gp
import numpy as np
import pandas as pd

from . import scenario_generation as sg
from .community_models import CommunityModel, make_case
from .data_loader import ROOT_DIR, load_community
from .member_models import HOURS
from .pricing_models import PricingModel
from .stochastic_pricing import (
    PRICE_BOUNDS, SOFT_WEIGHT, TOL, StochasticPricing, central_prices, fit_guides,
    metrics, outside_costs, replay, scenario_case, summary, validate,
)

RESULTS = ROOT_DIR / "results" / "q3_d1"
EXPERIMENTS = {
    "expected": "expected_soft_best",
    "cvar": "cvar_soft_best",
    "chance": "chance_soft_best",
    "strict-best": "expected_strict_best",
    "strict-i": "expected_strict_i",
}


def save_draw(draw):
    """Keep the official draw identifiers and exponents needed to reproduce a day."""
    return dict(id=draw["id"], theta=draw["theta"], probability=draw["probability"],
                index={q: {cid: draw["index"][q, cid] for cid in draws}
                       for q, draws in draw["theta"].items()})


def check_draws(draws, recorded):
    """Confirm that the official generator reproduces the recorded full-study draws."""
    for draw, saved in zip(draws, recorded, strict=True):
        actual = save_draw(draw)
        if actual["id"] != saved["id"] or actual["index"] != saved["index"]:
            raise RuntimeError(f"Scenario {actual['id']} has different draw indices.")
        for quantity, values in actual["theta"].items():
            if any(not np.isclose(value, saved["theta"][quantity][cid], rtol=0, atol=1e-12)
                   for cid, value in values.items()):
                raise RuntimeError(f"Scenario {actual['id']} has different preference exponents.")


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


def read_q2_prices(path):
    """Read the Q2 budget-balance column with one price per hour, in order."""
    frame = pd.read_csv(path, index_col=0)
    if not np.array_equal(frame.index, list(HOURS)):
        raise ValueError("Expected 24 rows indexed from hour 0 to 23.")
    prices = frame["2 +BB"].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or np.any(prices < PRICE_BOUNDS[0] - TOL) or np.any(
            prices > PRICE_BOUNDS[1] + TOL):
        raise ValueError("The saved prices fall outside the Q2 price bounds.")
    return prices


def q2_budget_handoff(base, outside, limit, threads, prices_file):
    """Reuse a compatible Q2 price vector or run its fixed-dispatch test."""
    central = CommunityModel(base, "C")
    with central.m:
        central.solve()
        if central.status != "optimal":
            raise RuntimeError(f"Central benchmark returned {central.status}")
        net = np.array([central.net(p.cid) for p in base.members])
        own = np.array([[central.ev(central.mem[p.cid][key]) for key in ("pv_cost", "disutility")]
                        for p in base.members])

        if prices_file.is_file():
            try:
                prices = read_q2_prices(prices_file)
            except (OSError, KeyError, ValueError) as exc:
                print(f"Q2 prices could not be reused ({exc}). Running the fixed-dispatch price test.", flush=True)
            else:
                row = metrics(base, net, own, prices, outside)
                independent = replay([base], [outside], prices)[0]
                follower_gap = max(
                    abs(row[key] - independent[key]) for key in row if key.startswith("ir_gap_")
                )
                if abs(row["surplus_DKK"]) <= 1e-3 and follower_gap <= 1e-3:
                    print(f"Reusing Q2 budget-balanced prices from {prices_file}", flush=True)
                    return prices, row, dict(
                        status="validated", source="Q2_saved_prices", runtime_seconds=0.0,
                        prices_sha256=sha256(prices_file.read_bytes()).hexdigest(),
                        max_follower_gap_DKK=follower_gap, budget_residual_DKK=abs(row["surplus_DKK"]),
                    )
                print("Saved Q2 prices failed the budget or follower check. Running the fixed-dispatch price test.",
                      flush=True)

        pricing = PricingModel(base, bb="eq", reg=1e-3)
        with pricing.m:
            pricing.m.Params.Threads = threads
            pricing.fix_dispatch(central.dispatch()).solve(time_limit=limit)
            info = dict(status=pricing.status, runtime_seconds=pricing.runtime,
                        source="Q2_fixed_C_dispatch")
            if not pricing.feasible:
                return None, None, info
            prices = pricing.prices().loc[list(HOURS), "x"].to_numpy()
            row = metrics(base, net, own, prices, outside)
            checks = pricing.checks()
            if abs(row["surplus_DKK"]) > 1e-3 or checks["strong_duality_residual_DKK"] > 1e-3:
                raise RuntimeError("The fixed-dispatch Q2 handoff failed its payment or budget check.")
            return prices, row, {**info, **checks}


def run_study(experiment, recorded, folder, quick, q2_prices, *, no_time_limit=False, threads=None):
    """Fit one study and save its prices, scenario outcomes, and solver status."""
    name = EXPERIMENTS[experiment]
    kind = experiment if experiment in ("cvar", "chance") else "expected"
    options = dict(recorded["experiments"][name], quick=quick,
                   q2_handoff=experiment == "expected" and not quick)
    if quick:
        options.update(counts=[1, 2] if kind == "expected" else [2], test_count=3,
                       time_limit=3.0, soft=True)
        if kind == "cvar":
            options["risk_weights"] = [0, 1]
        if kind == "chance":
            options["epsilons"] = [0, 0.5]
    if no_time_limit:
        options["time_limit"] = None
    if threads is not None:
        options["threads"] = threads
    args = SimpleNamespace(**options)
    use_guides = kind == "chance" and args.tie_guide
    output = folder / name
    if output.resolve() != output:
        raise ValueError(f"Choose a regular Q3 result directory at {output}.")

    community = load_community(day=args.day)
    base = make_case(community)
    validation = {}
    train_seed, test_seed = recorded["training_seed"], recorded["test_seed"]
    if kind == "expected":
        _, [nominal] = scenario_data(community, base, 1, train_seed, uncertain=False)
        for p, q in zip(base.members, nominal.members, strict=True):
            if (abs(p.E_min - q.E_min) > TOL or not np.allclose(p.l_lo, q.l_lo, rtol=0, atol=TOL)
                    or not np.allclose(p.l_hi, q.l_hi, rtol=0, atol=TOL)):
                raise RuntimeError("The one-scenario limit does not reproduce the nominal inputs.")
        validation = validate(nominal, outside_costs(nominal, args.reference), args.threads,
                              time_limit=None if no_time_limit else 10)
        print(f"Deterministic limit ({validation['members']} members): "
              f"C, Q2 and Q3 expected, CVaR and chance costs = {validation['Q3_cost_DKK']:.4f} DKK", flush=True)
    if args.quick:
        selected = [base.member(cid) for cid in ("C1", "C4_PVB")]
        share = sum(p.kappa for p in selected)
        members = [replace(p, kappa=p.kappa / share) for p in selected]
        base = replace(base, members=members, cap=base.cap * share)
        print("Quick validation: 2 members, 2 training draws, 3 holdout draws.", flush=True)

    size = max(args.counts)
    train_draws, train = scenario_data(community, base, size, train_seed)
    test_draws, test = scenario_data(community, base, args.test_count, test_seed)
    if not quick:
        check_draws(train_draws, recorded['training'][:size])
        check_draws(test_draws, recorded['test'])
    base_outside = outside_costs(base, args.reference)
    train_outside = [outside_costs(case, args.reference) for case in train]
    test_outside = [outside_costs(case, args.reference) for case in test]
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).is_symlink() for name in
           ("summary.csv", "prices.csv", "scenario_results.csv", "scenarios.json", "tie_schedules.csv")):
        raise RuntimeError("Use regular output files in the result directory.")
    inputs = (sorted((ROOT_DIR / "data").glob("*.json"))
              + sorted((ROOT_DIR / "src").glob("*.py")) + [ROOT_DIR / "runq3.py"])
    metadata = dict(experiment=experiment, options=options,
                    members=[p.cid for p in base.members], cap_kW=base.cap.tolist(),
                    input_sha256={p.relative_to(ROOT_DIR).as_posix(): sha256(p.read_bytes()).hexdigest()
                                  for p in inputs},
                    gurobi_version=list(gp.gurobi.version()), training_seed=train_seed,
                    test_seed=test_seed, training=[save_draw(d) for d in train_draws],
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
        prices, fitted, info = q2_budget_handoff(base, base_outside, args.time_limit, args.threads, q2_prices)
        metadata["q2_handoff"] = info
        handoff = dict(policy="Q2_BB", n=1, settlement="Q2 exact BB", reference=args.reference,
                       status=info["status"], source=info["source"],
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


def run(experiment, *, quick=False, q2_prices=None, no_time_limit=False, threads=None):
    """Run the selected studies and generate a comparison from completed outputs."""
    folder = RESULTS / ("quick" if quick else "full")
    if folder.resolve() != folder:
        raise ValueError(f"Choose a regular Q3 result directory at {folder}.")
    if experiment != "plot":
        recorded = sg.load_json("q3_scenarios.json")
        prices_file = q2_prices or ROOT_DIR / "results" / "q2_base_d1" / "prices.csv"
        studies = (name for name in EXPERIMENTS if not quick or not name.startswith("strict-")) \
            if experiment == "all" else (experiment,)
        for name in studies:
            print(f"Running Q3 {name}", flush=True)
            run_study(name, recorded, folder, quick, prices_file,
                      no_time_limit=no_time_limit, threads=threads)
    if experiment in ("all", "plot"):
        from .plots_q3 import plot_comparison

        plot_comparison(folder, quick)
