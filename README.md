# burn rl: rate-only PPO for burn resuscitation, in silico

Code and results for an in silico study. A reinforcement-learning agent (PPO) adjusts only the hourly
crystalloid infusion rate for virtual burn patients. It is compared with the Parkland and modified Brooke formulas,
with and without hourly urine-output (UO) titration. The patients come from a two-compartment burn-fluid ODE model.
The repository also has a one-line bedside rule read off the trained policy.

Everything here is simulation. Nothing in this repository is clinical advice.

## Arms

| Arm | Starting rate | Hourly adjustment |
|---|---|---|
| A1 | Parkland (4 mL/kg/%TBSA) | none (open-loop schedule) |
| A2 | Parkland | ±20 % when UO is outside 0.5–1.0 mL/kg/h |
| A3 | Modified Brooke (2 mL/kg/%TBSA) | ±20 %, as A2 |
| A4 | Parkland | PPO policy: −20, −10, 0, +10 or +20 % |
| A5 | Modified Brooke | PPO policy (trained from Parkland only) |

Each episode covers 48 h. The first hour runs at the formula rate, followed by 47 hourly decisions. Arms and the policy see
measured UO, which has AR(1) relative error (SD 0.12, φ 0.5) and a 5-mL reading. The reward uses true UO.

## Results in this repository

Test cohort: 500 virtual patients, opened once, after the five PPO policies were hashed and locked
(`runs/run3_combined/ppo/LOCK.json`).

| Primary comparison, A4 − A2 | Mean paired difference (95 % bootstrap CI) | Criterion | Met |
|---|---|---|---|
| H1: time in target UO range (%-points) | +46.9 (45.8 to 48.0) | CI lower bound > 0 and mean ≥ 10 | yes |
| H2: 24-h volume (mL/kg/%TBSA) | −0.21 (−0.22 to −0.20) | CI upper bound < +0.5 | yes |

Every secondary outcome, the robustness scenarios R1–R5 and the A5 − A3 comparison are in
`runs/run3_combined/evaluation/test_results.xlsx`.

The bedside rule (exploratory, post hoc) is P = UO + 3 × (UO − UO_prev): raise the rate 10 % if P < 0.5, lower it 20 % if P > 1.0,
otherwise hold. It was fixed (`runs/formula_distillation/FROZEN.json`) before it was tested on a held-out
cohort of 500 patients. It was then also run in the protocol V5 simulator, where it gained time in range at UO noise
SD 0.05 and lost time in range at SD 0.15 (`runs/formula_distillation/structural.json`).

## Install

Python 3.12.

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

(or `uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python -r requirements.txt`)

## Run

Run the commands from the repository root. `PYTHONPATH=src` puts the `burnrl` package on the path.

```sh
.venv/bin/python -m pytest -q src/tests                          # 32 tests, a few seconds
PYTHONPATH=src .venv/bin/python -m burnrl.calibrate              # ~35 s  -> runs/run3_combined/calibration/
PYTHONPATH=src .venv/bin/python -m burnrl.train --smoke          # 20k steps x 5 seeds -> runs/run3_combined/ppo_smoke/
PYTHONPATH=src .venv/bin/python -m burnrl.train                  # 1e6 steps x 5 seeds, ~15 min -> runs/run3_combined/ppo/
PYTHONPATH=src .venv/bin/python -m burnrl.evaluate               # test cohort; refuses because results already exist
```

Audits and the bedside rule (validation and held-out cohorts only; none of them opens the test cohort):

```sh
PYTHONPATH=src .venv/bin/python src/audit/acceptance_tests.py    # simulator acceptance tests T1–T6
PYTHONPATH=src .venv/bin/python src/audit/counterfactuals.py     # what-if variants of the simulator and comparators
.venv/bin/python src/audit/formula_distillation.py               # bedside rule, held-out cohort
.venv/bin/python src/audit/formula_structural.py                 # bedside rule in the protocol V5 simulator
```

The PPO step reads the calibrated parameters from `runs/run3_combined/calibration/calibrated.json`. The
evaluation and audits load the locked policies from `runs/run3_combined/ppo/seed*/final.zip`. Both are included, so you
can rerun any stage without retraining. If you retrain into `runs/run3_combined/ppo/`, the locked policies there are
overwritten. Use `--out` to write somewhere else.

## Reproducibility

- All randomness comes from one master seed (20261121) split into separate streams with `numpy.random.SeedSequence`:
  1 training, 2 calibration, 3 test (locked), 4 validation, 5 face validation, 6 rule derivation, 7 rule held-out
  (`src/burnrl/config.py::SEED_RANGES`).
- Every arm sees the same UO-noise draws (common random numbers).
- `LOCK.json` holds the SHA-256 of each policy. `burnrl.evaluate` checks these hashes before it runs.
- Departures from the study protocol (V5) are listed in `src/burnrl/config.py::DEVIATIONS` and in the README sheet of
  each output workbook. Some entries refer to earlier runs that are not part of this repository.

## Layout

| Path | What |
|---|---|
| `src/burnrl/config.py` | Every model, cohort, arm and RL number; seed ranges; `DEVIATIONS` |
| `src/burnrl/cohort.py` | Virtual-patient sampling; seed streams; the locked test cohort |
| `src/burnrl/model.py` | Two-compartment ODE, vectorised RK4, `BatchSim` (hour by hour), `simulate` |
| `src/burnrl/arms.py` | Parkland / Brooke open-loop and UO-titrated arms (A1–A3) |
| `src/burnrl/metrics.py` | Outcomes (time in range, 24-h volume, oliguric and over-resuscitated hours, …) |
| `src/burnrl/calibrate.py` | Grid search over k_leak,0 median and θ; checks C1, C2, S1–S4, D1 |
| `src/burnrl/env.py` | Gymnasium environment (7-dim state, 5 actions, reward) |
| `src/burnrl/train.py` | Stable-Baselines3 PPO, 5 seeds in parallel; validation cohort → `validation.xlsx` |
| `src/burnrl/ppo_arm.py` | A trained policy behind the arm interface (A4, A5) |
| `src/burnrl/evaluate.py` | Policy lock and the single test-cohort evaluation (H1, H2, secondary, R1–R5) |
| `src/burnrl/rule_arm.py` | The bedside rule (`ProjectedUO`) and level titration with a set step |
| `src/burnrl/face_validation.py` | Builds and scores the blinded face-validation packet (the rating-form template is not included) |
| `src/tests/` | RK4 vs RK45, mass balance, schedules, titration, seeds, env checker, reward, env ≡ simulate + adapter |
| `src/audit/` | Acceptance tests, counterfactuals, bedside-rule held-out and structural checks |
| `src/reference_sim/burnsim.py` | Independent reference simulator; the tests check that the cohort generator matches it exactly |
| `src/protocol_v5_sim/` | The protocol V5 simulator and its calibration, used only by `formula_structural.py` |
| `runs/run3_combined/` | Calibration, locked PPO policies with training logs, validation, test results, audit output |
| `runs/formula_distillation/` | Frozen rule, held-out results, structural check, the derivation scripts as run |

`runs/formula_distillation/derivation_scripts/` are the exploratory scripts as they were run. `explore.py` writes
the per-decision PPO actions to `d.pkl` (about 22 MB, not committed), and `start.py` reads that file.

## License

MIT (see `LICENSE`).
