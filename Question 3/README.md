# Question 3

Question 3 chooses a single vector of 24 hourly prices before members' load preferences are known. Each scenario then has its own member schedules, feeder flows, payments and costs. Run these scripts from the team repository root, the folder containing `runq1.py`, `runq2.py`, `data` and `src`.

## Set up VS Code on Windows

1. In VS Code, choose **File > Open Folder** and open the cloned repository root.
2. Choose **Terminal > New Terminal** and use PowerShell. Install the dependencies in a virtual environment using the commands below. The validation used Python 3.13 and Gurobi 13.0.1. Use a Gurobi 13 academic license or another compatible license that covers the model size.
3. In VS Code, run **Python: Select Interpreter** and choose `Question 3\.venv\Scripts\python.exe`.

```powershell
python --version
python -m venv ".\Question 3\.venv"
& ".\Question 3\.venv\Scripts\Activate.ps1"
python -m pip install -r ".\Question 3\requirements.txt"
```

If PowerShell blocks activation, invoke `& ".\Question 3\.venv\Scripts\python.exe"` in place of `python` in the install and run commands.

## Quick validation

The expected-cost command first tests the deterministic limit on the full 16-member d1 case. It compares Q1's central benchmark with the updated Q2 fixed-dispatch price test and the one-scenario Q3 formulation, with settlement disabled for that comparison. The quick study then uses members C1 and C4_PVB, their combined share of the actual cap with the original individual allocations, two training draws and three holdout draws. It allows three seconds per main pricing solve and uses two threads. The smaller model exercises load, PV, storage, settlement, the CVaR objective, the joint cap constraint, independent replay and the optional schedule guide.

```powershell
python -B ".\Question 3\q3_expected.py" --quick --reference best
python -B ".\Question 3\q3_cvar.py" --quick --reference best
python -B ".\Question 3\q3_chance.py" --quick --reference best --tie-guide
python -B ".\Question 3\plot_q3.py" --quick
```

Look for the deterministic check, an incumbent for each ordinary quick policy and the saved output paths. The quick files are in `Question 3\results\quick` and the figure is `q3_holdout.pdf` in that folder. A guide can be unavailable at a particular target. Quick outcomes are for checking the implementation.

## Full analysis

Run Q3 directly. It loads the shared inputs, solves the R and I outside-option LPs and obtains C prices internally. The deterministic check and the optional Q2 handoff each solve one bounded Q2 price test. The handoff tests Q2's budget-balanced price at C's dispatch and replays the returned prices on the study draws. The DP baseline is fitted separately on mean-exponent preferences with the Q3 settlement rules.

The five study commands below reproduce the original experiment design against the updated code. They use day d1, the full 16-member community, 100 common holdout draws and an 18-second limit on each main MILP. Building models, finding starts and replaying policies take additional time. The main comparison uses the cheaper of R and I for each member on each realized day and prices expected settlement violations at 10 DKK per DKK. The strict runs test exact expected budget balance and expected individual rationality under two benchmarks.

```powershell
python -B ".\Question 3\q3_expected.py" --reference best --soft --counts 1 5 10 --threads 2 --time-limit 18 --q2-handoff --output full/expected_soft_best
python -B ".\Question 3\q3_cvar.py" --reference best --soft --counts 10 --risk-weights 0 0.25 1 --threads 2 --time-limit 18 --output full/cvar_soft_best
python -B ".\Question 3\q3_chance.py" --reference best --soft --counts 10 --epsilons 0.10 0.20 0.30 --tie-guide --threads 2 --time-limit 18 --output full/chance_soft_best
python -B ".\Question 3\q3_expected.py" --reference best --counts 5 --threads 2 --time-limit 18 --output full/expected_strict_best
python -B ".\Question 3\q3_expected.py" --reference I --counts 5 --threads 2 --time-limit 18 --output full/expected_strict_i
python -B ".\Question 3\plot_q3.py"
```

Each experiment saves files in its own folder under `Question 3\results\full`. The plot combines the three soft studies into `q3_holdout.pdf`. If the team also needs all Q2 tables, run `python -B .\runq2.py` separately from the team root. That command runs the full Q2 experiment and writes its own results in the team's root `results` folder. The reported three-hour runtime is a team estimate.

## Recorded scenarios

The [scenarios](scenarios/) folder records the five full experiments used for the group report, including the seeds, sampled indices, member exponents, and run settings. The commands above use the same draws and save fresh solver outputs under the ignored results folder.

## Read the results

| File | Contents |
| --- | --- |
| `scenarios.json` | Solver version, options, member IDs, input hashes, scenario indices, probabilities and exponents, seeds and completion status. A fit with N draws uses its first N training records at weight 1/N. |
| `summary.csv` | Solver status, incumbent source, objective and bound in DKK, relative gap, model size, solve and start times, residuals, and fit/replay statistics. |
| `prices.csv` | Each available price vector in DKK/kWh, one row per hour, indexed from 0 to 23. |
| `scenario_results.csv` | Cost components, cap excess, surplus, and participation by policy, sample and scenario. |
| `tie_schedules.csv` | Optional member schedule guides in kW. |

A finished run marks `complete` in the JSON file. `time_limit` with an incumbent means the reported solution passed the checks within tolerance. Check its gap before drawing conclusions about the relative optima. A time limit without an incumbent leaves feasibility unresolved. Use the independent training replay to see what changes when members choose their own optimal schedules. Use the common holdout to compare policies on new draws. The repository's ignore rules exclude generated `results` folders. Include the fresh scenario files and any results cited in your report when delivering the submission.

## Model and shared inputs

- Q1 supplies the same day profile, wholesale prices, tariffs, DSO cap, discount and excess penalty, and the same load, PV and cyclic battery constraints. The Q1 LPs provide R/I outside costs and central dispatch and dual prices.
- Q2 supplies the follower LP and big-M KKT conditions, the price range of -5 to 20 DKK/kWh, and the strong-duality payment identity. One price is shared by all members and scenarios. Q3 meters net imports and exports and charges the contractual penalty on actual excess. Capacities are in kW, daily energy and excess are in kWh and monetary amounts are in DKK. Each interval lasts one hour.
- The supplied scenario generator draws one profile exponent per member from the given distribution on [0.8, 1.2]. The same exponent applies to all 24 hours. Daily minimum energy equals the scenario reference energy, hourly bounds follow the scenario reference and slopes stay fixed. Training uses seed 467501 and holdout uses seed 467502.
- SDP-E minimizes mean community cost. It targets zero expected surplus and a nonpositive expected cost gap for each member. SDP-CVaR adds a weighted 95% upper-tail community cost. SDP-CC limits the share of training days with any hour over the cap using one indicator per day. Physical cost is grid cost plus PV and discomfort. Soft settlement adds slack penalties to the objective. The optional schedule guide selects a nearby net schedule within each member's price-optimal responses.
- To trace settlement in the code, let `x` be the hourly prices, `q` a member's hourly net imports, and `F` its PV and discomfort cost. Its bill is `x @ q` and its total cost is `x @ q + F`. The follower dual gives that total, so the model subtracts `F` to recover the bill. Manager surplus is the sum of those bills less the grid cost. Each participation gap is the member's total cost less its outside cost.
- All three pricing formulations are MILPs. For N scenarios, m members and 24 hours, the follower models scale as O(N x m x 24) in variables, constraints and binaries. A positive CVaR weight adds N + 1 continuous variables and N rows. The chance constraint adds N binaries and 24N + 1 rows. The fitted chance rate applies to the model's training dispatch. The independent replays measure the realized breach rate.
