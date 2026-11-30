"""Train PPO (protocol §3.7) and evaluate on the validation cohort.

    python -m burnrl.train --smoke          # 20k steps x 5 seeds -> runs/run3_combined/ppo_smoke/
    python -m burnrl.train                  # 1e6 steps x 5 seeds -> runs/run3_combined/ppo/
    python -m burnrl.train --validate-only  # re-run validation on saved checkpoints

SB3 PPO with default hyperparameters, one env (so n_steps 2048 is the rollout
size the protocol names), patients resampled every episode, UO noise 0.05. The
final checkpoint of each seed is saved and used; there is no checkpoint picking.
Seeds train in parallel processes, one torch thread each.

Validation (100 patients, seed range 4) runs A1-A5 with UO noise 0.05 and the
same noise draws for every arm. It is for tuning only; the test cohort is not touched here.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .arms import ARM_LABELS, standard_arms
from .cohort import Population, cohort
from .config import OUTPUTS, RLConfig
from .env import CALIBRATED, BurnEnv, load_calibrated
from .metrics import outcomes
from .model import simulate
from .ppo_arm import PPOArm

ROOT = Path(__file__).resolve().parents[2]
ARM_LABELS = {**ARM_LABELS, "A4": "PPO from Parkland rate", "A5": "PPO from Brooke rate"}
EVAL_NOISE_SD = None  # None = cfg.obs_sigma (AR(1) relative error, as in training)
EVAL_NOISE_SEED = 0
KEY = ["ttr", "vol24", "vol48", "gt6", "ivy", "oliguric_h", "over_h", "peak_v2", "min_v1_pct", "rate_changes"]


def train_one(seed: int, steps: int, out: str) -> dict:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

    torch.set_num_threads(1)
    d = Path(out) / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    env = Monitor(BurnEnv(seed=seed), str(d / "monitor"))
    model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=0)
    t = time.time()
    model.learn(total_timesteps=steps)
    model.save(d / "final")
    return {"seed": seed, "steps": steps, "seconds": round(time.time() - t, 1)}


def run_arms(pop: Population, arms: dict, cfg, noise_sd: float | None = EVAL_NOISE_SD, obs_delay: int = 0) -> dict:
    """Simulate each arm with identical noise draws (common random numbers)."""
    res = {}
    for name, arm in arms.items():
        rec = simulate(pop, arm, cfg, obs_sigma=noise_sd, rng=np.random.default_rng(EVAL_NOISE_SEED),
                       obs_delay=obs_delay)
        res[name] = (rec, outcomes(rec, pop, cfg))
    return res


def boot_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def validate(out: Path, seeds) -> None:
    from stable_baselines3 import PPO

    cfg, popcfg, armcfg = load_calibrated()
    pop = Population.from_draws(cohort("validation", 100), popcfg)
    base = run_arms(pop, standard_arms(armcfg), cfg)
    summary, paired, per_patient = [], [], []
    for name, (_, o) in base.items():
        summary.append({"arm": name, "seed": "-", **{k: float(np.mean(o[k])) for k in KEY},
                        "ttr_median": float(np.median(o["ttr"])), "vol24_median": float(np.median(o["vol24"]))})
    for s in seeds:
        model = PPO.load(out / f"seed{s}" / "final", device="cpu")
        res = run_arms(pop, {"A4": PPOArm(model, armcfg.parkland_ml_kg_pct, armcfg),
                             "A5": PPOArm(model, armcfg.brooke_ml_kg_pct, armcfg)}, cfg)
        for name, (_, o) in res.items():
            summary.append({"arm": name, "seed": s, **{k: float(np.mean(o[k])) for k in KEY},
                            "ttr_median": float(np.median(o["ttr"])), "vol24_median": float(np.median(o["vol24"]))})
        for ppo, ref in (("A4", "A2"), ("A5", "A3")):
            for k in ("ttr", "vol24", "peak_v2", "oliguric_h", "rate_changes"):
                diff = res[ppo][1][k] - base[ref][1][k]
                lo, hi = boot_ci(diff)
                paired.append({"comparison": f"{ppo} - {ref}", "seed": s, "outcome": k,
                               "mean_diff": float(diff.mean()), "ci_lo": lo, "ci_hi": hi})
        o4 = res["A4"][1]
        per_patient.append(pd.DataFrame({"seed": s, "id": pop.ids, "tbsa": pop.tbsa, "inh": pop.inh, "k0": pop.k0,
                                         **{f"A4_{k}": o4[k] for k in ("ttr", "vol24", "peak_v2")},
                                         **{f"A2_{k}": base["A2"][1][k] for k in ("ttr", "vol24", "peak_v2")}}))

    summary = pd.DataFrame(summary)
    summary.insert(1, "label", summary["arm"].map(ARM_LABELS))
    paired = pd.DataFrame(paired)
    pooled = (paired.groupby(["comparison", "outcome"], sort=False)[["mean_diff", "ci_lo", "ci_hi"]].mean()
              .reset_index().rename(columns={"ci_lo": "mean_of_seed_ci_lo", "ci_hi": "mean_of_seed_ci_hi"}))

    curves = []
    for s in seeds:
        m = pd.read_csv(out / f"seed{s}" / "monitor.monitor.csv", skiprows=1)
        m["steps"] = m["l"].cumsum()
        m["return_ma100"] = m["r"].rolling(100, min_periods=1).mean()
        curves.append(m.iloc[::20].assign(seed=s)[["seed", "steps", "r", "return_ma100"]])

    readme = pd.DataFrame([
        ("purpose", "PPO validation-cohort results (protocol §3.7). For hyperparameter tuning only; not the test cohort."),
        ("cohort", "validation (seed range 4), n=100, calibrated parameters from " + str(CALIBRATED.relative_to(ROOT))),
        ("eval UO noise", f"sd {EVAL_NOISE_SD} mL/kg/h, same draws for every arm (seed {EVAL_NOISE_SEED})"),
        ("policy", "final checkpoint per seed, deterministic actions"),
        ("paired CI", "patient-level bootstrap, 2000 resamples, per seed; 'pooled' averages over seeds"),
        ("rl config", json.dumps(RLConfig().as_dict())),
        ("python", platform.python_version()),
    ], columns=["item", "value"])
    path = out / "validation.xlsx"
    with pd.ExcelWriter(path) as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        summary.to_excel(xw, sheet_name="Summary", index=False)
        pooled.to_excel(xw, sheet_name="Paired_pooled", index=False)
        paired.to_excel(xw, sheet_name="Paired_by_seed", index=False)
        pd.concat(per_patient).to_excel(xw, sheet_name="Per_patient_A4_A2", index=False)
        pd.concat(curves).to_excel(xw, sheet_name="Learning_curves", index=False)
    print(f"wrote {path}")
    cols = ["arm", "seed", "ttr", "vol24", "peak_v2", "oliguric_h", "over_h", "min_v1_pct", "rate_changes"]
    print(summary[cols].round(2).to_string(index=False))
    print(pooled.round(2).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="20k steps per seed, outputs/ppo_smoke")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(RLConfig().seeds))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--validate-only", action="store_true")
    a = ap.parse_args(argv)
    steps = a.steps or (20_000 if a.smoke else RLConfig().total_timesteps)
    out = a.out or OUTPUTS / ("ppo_smoke" if a.smoke else "ppo")
    out.mkdir(parents=True, exist_ok=True)
    if not a.validate_only:
        t = time.time()
        with ProcessPoolExecutor(max_workers=len(a.seeds)) as ex:
            runs = list(ex.map(train_one, a.seeds, [steps] * len(a.seeds), [str(out)] * len(a.seeds)))
        meta = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps_per_seed": steps, "runs": runs,
                "wall_seconds": round(time.time() - t, 1), "rl": RLConfig().as_dict(),
                "calibrated": json.loads(CALIBRATED.read_text())["population"]}
        (out / "train_meta.json").write_text(json.dumps(meta, indent=2))
        print(f"trained {len(runs)} seeds x {steps} steps in {meta['wall_seconds']} s")
    validate(out, a.seeds)


if __name__ == "__main__":
    main()
