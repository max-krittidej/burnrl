"""Final evaluation on the locked test cohort (protocol §3.8-3.10).

    python -m burnrl.evaluate --lock   # hash and write-protect runs/run3_combined/ppo/seed*/final.zip
    python -m burnrl.evaluate          # test-cohort run -> runs/run3_combined/evaluation/

The test cohort (500 patients, seed range 3) is opened only here, only after the
policies are locked: the run refuses if results already exist, or without
--third-opening-approved. Run 3 is the study's third test evaluation (runs 1 and 2
are archived). Its patients differ from those of runs 1-2 because the cohort generator
changed, but they use the same random stream, and run 3 was designed after the
run 1-2 test results were known.

Estimand (§3.10): mean paired difference PPO - comparator, computed per seed and
averaged over the 5 seeds. The 95% CI is a patient-level bootstrap (2000
resamples) of the seed-averaged per-patient differences, whose mean equals the
average of the per-seed means.

Analysis choices the protocol does not specify (also written to the README sheet):
- UO measurement error in the main analysis is the training model (AR(1) relative
  error SD 0.12, phi 0.5, 5 mL reading), with the same draws for every arm (common
  random numbers). R2 uses SD 0.24 and 0.48.
- Binary outcomes (gt6, ivy): the PPO event counts per patient if it occurs in
  >= 3 of 5 seeds (majority vote), for the McNemar test only; effect sizes use
  the seed-averaged proportions.
- Holm adjustment runs over all secondary tests (every outcome x comparator, minus
  the two co-primary A4 - A2 tests).
- Sensitivity (fixed before opening): A4/A5 vs the run 2 reading of A2/A3 (titration x the
  hour-8/24 schedule steps), same patients and noise; effect sizes and CI only.
- R1 "jointly" = all 8 combinations of +-30% on k_leak,0, tau and K_renal.
- R3: the 1-hour delay applies to every arm that reads UO (A2-A5), not only PPO.
- MCSE: patient-level SD(d)/sqrt(n) and seed-level SD(per-seed means)/sqrt(5).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import stat
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .arms import schedule_titration_arms, standard_arms
from .cohort import Population, cohort
from .config import DEVIATIONS, OUTPUTS, RUN, RLConfig
from .env import CALIBRATED, load_calibrated
from .ppo_arm import PPOArm
from .train import ARM_LABELS, EVAL_NOISE_SD, EVAL_NOISE_SEED, run_arms

ROOT = Path(__file__).resolve().parents[2]
PPO_DIR = OUTPUTS / "ppo"
LOCK = PPO_DIR / "LOCK.json"
OUT = OUTPUTS / "evaluation"
N_TEST = 500
N_BOOT = 2000
BOOT_SEED = 20261122

H1_MID = 10.0  # TTR percentage points
H2_MARGIN = 0.5  # mL/kg/%TBSA

CONTINUOUS = ["ttr", "vol24", "vol48", "oliguric_h", "over_h", "peak_v2", "rate_changes"]
BINARY = ["gt6", "ivy"]
OUTCOMES = CONTINUOUS + BINARY
EXTRA = ["min_v1_pct", "peak_v1_pct"]  # reported, not tested
HIGHER_BETTER = {"ttr"}
COMPARATORS = ["A1", "A2", "A3"]  # A4 vs each; A5 vs A3 is E1


# ----------------------------------------------------------------------------- lock
def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lock(seeds=RLConfig().seeds) -> dict:
    if LOCK.exists():
        raise FileExistsError(f"{LOCK} already exists; the policy is locked.")
    files = {f"seed{s}/final.zip": _sha256(PPO_DIR / f"seed{s}" / "final.zip") for s in seeds}
    meta = json.loads((PPO_DIR / "train_meta.json").read_text())
    rec = {"locked": time.strftime("%Y-%m-%dT%H:%M:%S"), "seeds": list(seeds), "sha256": files,
           "train_created": meta["created"], "steps_per_seed": meta["steps_per_seed"], "rl": meta["rl"]}
    LOCK.write_text(json.dumps(rec, indent=2))
    for rel in [*files, "LOCK.json"]:
        p = PPO_DIR / rel
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return rec


def verify_lock() -> dict:
    if not LOCK.exists():
        raise PermissionError("Policy not locked. Run `python -m burnrl.evaluate --lock` first.")
    rec = json.loads(LOCK.read_text())
    for rel, h in rec["sha256"].items():
        if _sha256(PPO_DIR / rel) != h:
            raise RuntimeError(f"{rel} changed after locking.")
    return rec


# ----------------------------------------------------------------------------- stats
def boot_ci(x: np.ndarray, seed: int = BOOT_SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def paired(d: np.ndarray, outcome: str) -> dict:
    """d: (n_seeds, n_patients) paired differences PPO - comparator."""
    d = np.atleast_2d(d)
    dbar = d.mean(axis=0)
    lo, hi = boot_ci(dbar)
    seed_means = d.mean(axis=1)
    better = d > 0 if outcome in HIGHER_BETTER else d < 0
    worse = d < 0 if outcome in HIGHER_BETTER else d > 0
    return {"mean_diff": float(dbar.mean()), "ci_lo": lo, "ci_hi": hi,
            "mcse_patient": float(dbar.std(ddof=1) / np.sqrt(len(dbar))),
            "mcse_seed": float(seed_means.std(ddof=1) / np.sqrt(len(seed_means))) if len(seed_means) > 1 else np.nan,
            "sd_diff": float(dbar.std(ddof=1)),
            "pct_ppo_better": float(100 * better.mean()), "pct_ppo_worse": float(100 * worse.mean()),
            "seed_min": float(seed_means.min()), "seed_max": float(seed_means.max())}


def p_value(ppo: np.ndarray, ref: np.ndarray, outcome: str) -> tuple[str, float]:
    """ppo: (n_seeds, n), ref: (n,)."""
    if outcome in BINARY:
        a = (ppo.mean(axis=0) >= 0.5).astype(int)  # majority over seeds
        b, c = int(((a == 1) & (ref == 0)).sum()), int(((a == 0) & (ref == 1)).sum())
        p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
        return "McNemar exact", p
    d = ppo.mean(axis=0) - ref
    if np.allclose(d, 0):
        return "Wilcoxon signed-rank", 1.0
    return "Wilcoxon signed-rank", float(stats.wilcoxon(d, zero_method="wilcox").pvalue)


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def hypotheses(d_ttr: np.ndarray, d_vol24: np.ndarray) -> dict:
    t, v = paired(d_ttr, "ttr"), paired(d_vol24, "vol24")
    h1 = t["ci_lo"] > 0 and t["mean_diff"] >= H1_MID
    h2 = v["ci_hi"] < H2_MARGIN
    return {"ttr_diff": t["mean_diff"], "ttr_ci_lo": t["ci_lo"], "ttr_ci_hi": t["ci_hi"],
            "vol24_diff": v["mean_diff"], "vol24_ci_lo": v["ci_lo"], "vol24_ci_hi": v["ci_hi"],
            "H1_met": bool(h1), "H2_met": bool(h2), "both_met": bool(h1 and h2)}


# ----------------------------------------------------------------------------- runs
class Runner:
    def __init__(self, models: dict, armcfg, cfg):
        self.models, self.armcfg, self.cfg = models, armcfg, cfg

    def run(self, pop: Population, noise_sd: float | None = EVAL_NOISE_SD, obs_delay: int = 0, cfg=None) -> dict:
        """Returns {arm: outcomes} for A1-A3 and {arm: [outcomes per seed]} for A4/A5."""
        cfg = cfg or self.cfg
        base = run_arms(pop, standard_arms(self.armcfg), cfg, noise_sd, obs_delay)
        res = {k: o for k, (_, o) in base.items()}
        res["A4"], res["A5"] = [], []
        for s, m in self.models.items():
            r = run_arms(pop, {"A4": PPOArm(m, self.armcfg.parkland_ml_kg_pct, self.armcfg),
                               "A5": PPOArm(m, self.armcfg.brooke_ml_kg_pct, self.armcfg)}, cfg, noise_sd, obs_delay)
            res["A4"].append(r["A4"][1])
            res["A5"].append(r["A5"][1])
        return res


def stack(res, arm, k):
    return np.stack([o[k] for o in res[arm]]).astype(float)


def arm_summary(res: dict, label: str = "main") -> pd.DataFrame:
    rows = []
    for arm in ["A1", "A2", "A3", "A4", "A5"]:
        for k in OUTCOMES + EXTRA:
            x = stack(res, arm, k).mean(axis=0) if arm in ("A4", "A5") else res[arm][k].astype(float)
            q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
            rows.append({"analysis": label, "arm": arm, "label": ARM_LABELS[arm], "outcome": k,
                         "mean": x.mean(), "sd": x.std(ddof=1), "median": med, "q1": q1, "q3": q3})
    return pd.DataFrame(rows)


def comparisons(res: dict, ppo: str, refs, test: bool) -> pd.DataFrame:
    rows = []
    for ref in refs:
        for k in OUTCOMES + EXTRA:
            P, R = stack(res, ppo, k), res[ref][k].astype(float)
            row = {"comparison": f"{ppo} - {ref}", "outcome": k, **paired(P - R, k)}
            if test and k in OUTCOMES:
                row["test"], row["p"] = p_value(P, R, k)
            rows.append(row)
    return pd.DataFrame(rows)


def key_rows(res: dict, label: str, mask=None) -> dict:
    """A4 - A2 and A5 - A3 on the co-primaries, optionally in a subgroup."""
    m = slice(None) if mask is None else mask
    out = {"analysis": label, "n": int(np.ones(len(res["A1"]["ttr"]))[m].sum())}
    h = hypotheses(stack(res, "A4", "ttr")[:, m] - res["A2"]["ttr"][m],
                   stack(res, "A4", "vol24")[:, m] - res["A2"]["vol24"][m])
    out.update({f"A4-A2 {k}": v for k, v in h.items()})
    for k in ("ttr", "vol24"):
        e = paired(stack(res, "A5", k)[:, m] - res["A3"][k][m], k)
        out[f"A5-A3 {k}_diff"], out[f"A5-A3 {k}_ci_lo"], out[f"A5-A3 {k}_ci_hi"] = e["mean_diff"], e["ci_lo"], e["ci_hi"]
    for arm in ("A2", "A4"):
        out[f"{arm} ttr"] = float((stack(res, arm, "ttr").mean(axis=0) if arm == "A4" else res[arm]["ttr"])[m].mean())
        out[f"{arm} oliguric_h"] = float((stack(res, arm, "oliguric_h").mean(axis=0) if arm == "A4"
                                          else res[arm]["oliguric_h"])[m].mean())
    out["A4 min_v1_pct"] = float(stack(res, "A4", "min_v1_pct").mean(axis=0)[m].mean())
    return out


def evaluate(force: bool = False, third_opening_approved: bool = False) -> Path:
    from stable_baselines3 import PPO

    out_xlsx = OUT / "test_results.xlsx"
    if out_xlsx.exists() and not force:
        raise FileExistsError(f"{out_xlsx} exists. The test cohort is evaluated once (protocol §3.5).")
    if not third_opening_approved:
        raise PermissionError(f"The test cohort has already been opened twice (runs 1 and 2). Evaluating {RUN} on it "
                              "would be a third opening and needs the investigators' explicit decision; pass "
                              "--third-opening-approved only after that decision is recorded.")
    lock_rec = verify_lock()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg, popcfg, armcfg = load_calibrated()
    pop = Population.from_draws(cohort("test", N_TEST, allow_test=True), popcfg)
    models = {s: PPO.load(PPO_DIR / f"seed{s}" / "final", device="cpu") for s in lock_rec["seeds"]}
    R = Runner(models, armcfg, cfg)

    # Main analysis
    main = R.run(pop)
    h = hypotheses(stack(main, "A4", "ttr") - main["A2"]["ttr"], stack(main, "A4", "vol24") - main["A2"]["vol24"])
    primary = pd.DataFrame([{"outcome": "ttr", **paired(stack(main, "A4", "ttr") - main["A2"]["ttr"], "ttr"),
                             "criterion": f"CI lo > 0 and mean >= {H1_MID}", "met": h["H1_met"]},
                            {"outcome": "vol24", **paired(stack(main, "A4", "vol24") - main["A2"]["vol24"], "vol24"),
                             "criterion": f"CI hi < {H2_MARGIN}", "met": h["H2_met"]}])
    primary.insert(0, "hypothesis", ["H1 superiority", "H2 non-inferiority"])

    secondary = comparisons(main, "A4", COMPARATORS, test=True)
    is_primary = (secondary.comparison == "A4 - A2") & secondary.outcome.isin(["ttr", "vol24"])
    tested = secondary.p.notna() & ~is_primary
    secondary["p_holm"] = np.nan
    secondary.loc[tested, "p_holm"] = holm(secondary.loc[tested, "p"].to_numpy())
    secondary.loc[is_primary, "test"] = "co-primary (see Primary)"
    secondary.loc[is_primary, "p"] = np.nan

    e1 = comparisons(main, "A5", ["A3"], test=False)

    # Sensitivity: run 2 reading of A2/A3
    sched = {k: o for k, (_, o) in run_arms(pop, schedule_titration_arms(armcfg), cfg).items()}
    sens = pd.concat([comparisons({**main, **sched}, "A4", ["A2"], test=False),
                      comparisons({**main, **sched}, "A5", ["A3"], test=False)])
    sens["comparison"] += " (schedule-step titration)"
    sens["ref_mean"] = [float(sched["A2" if "A2" in c else "A3"][k].mean()) for c, k in zip(sens.comparison, sens.outcome)]

    # R1 parameters +-30%
    r1 = []
    params = ["k0", "tau", "k_renal"]
    scenarios = [(f"{p} x{f}", {p: f}) for p in params for f in (0.7, 1.3)]
    scenarios += [("joint " + ", ".join(f"{p} x{f}" for p, f in zip(params, fs)), dict(zip(params, fs)))
                  for fs in itertools.product((0.7, 1.3), repeat=3)]
    for name, fac in scenarios:
        r1.append(key_rows(R.run(pop.scaled(**fac)), f"R1 {name}"))
    # R2 noise, R3 delay
    r23 = [key_rows(main, "main (AR(1) SD 0.12)")]
    for sd in (0.24, 0.48):  # x2 and x4 the training SD 0.12, as 0.1/0.2 vs 0.05 in run 2
        r23.append(key_rows(R.run(pop, noise_sd=sd), f"R2 noise {sd}"))
    r23.append(key_rows(R.run(pop, obs_delay=1), "R3 UO delayed 1 h"))
    # R4 subgroups
    r4 = []
    for name, m in [("TBSA 20-39", (pop.tbsa >= 20) & (pop.tbsa < 40)), ("TBSA 40-59", (pop.tbsa >= 40) & (pop.tbsa < 60)),
                    ("TBSA 60-70", pop.tbsa >= 60), ("inhalation yes", pop.inh == 1), ("inhalation no", pop.inh == 0)]:
        r4.append(key_rows(main, f"R4 {name}", m))
    # R5 per seed
    r5 = []
    for i, s in enumerate(models):
        one = {**main, "A4": [main["A4"][i]], "A5": [main["A5"][i]]}
        row = key_rows(one, f"R5 seed {s}")
        for k in OUTCOMES + EXTRA:
            row[f"A4 {k}"] = float(main["A4"][i][k].mean())
        r5.append(row)

    per_patient = pd.DataFrame({"id": pop.ids, "weight": pop.weight, "tbsa": pop.tbsa, "inh": pop.inh, "k0": pop.k0,
                                "tau": pop.tau, "k_renal": pop.k_renal})
    for arm in ["A1", "A2", "A3", "A4", "A5"]:
        for k in OUTCOMES + EXTRA:
            per_patient[f"{arm}_{k}"] = stack(main, arm, k).mean(axis=0) if arm in ("A4", "A5") else main[arm][k]

    choices = [l.strip() for l in __doc__.split("protocol does not specify")[1].split("\n- ")[1:]]
    readme = pd.DataFrame([
        ("purpose", "Test-cohort evaluation of run 3 (combined model), after the policy was locked. Third test evaluation in the "
                    "study; runs 1 and 2 are archived and must be reported."),
        ("cohort", f"test, seed range 3, n={N_TEST}, calibrated parameters from {CALIBRATED.relative_to(ROOT)}"),
        ("policy", f"{PPO_DIR.relative_to(ROOT)}/seed*/final.zip, locked {lock_rec['locked']}, hashes verified; deterministic actions"),
        ("estimand", "mean paired difference PPO - comparator, per seed averaged over seeds; 95% CI = patient-level "
                     f"bootstrap ({N_BOOT}) of the seed-averaged per-patient differences"),
        ("H1", f"A4 - A2 TTR: CI lower bound > 0 and point estimate >= {H1_MID} points"),
        ("H2", f"A4 - A2 vol24: CI upper bound < +{H2_MARGIN} mL/kg/%TBSA"),
        ("overall", "PPO superior only if H1 and H2 are both met (intersection-union)"),
        ("result", f"H1 {'met' if h['H1_met'] else 'NOT met'}; H2 {'met' if h['H2_met'] else 'NOT met'}; "
                   f"overall {'superior' if h['both_met'] else 'NOT superior'}"),
        ("secondary", "effect sizes + 95% CI; Wilcoxon (continuous) / McNemar (binary), Holm-adjusted; descriptive"),
        ("E1", "A5 - A3, effect sizes and 95% CI only, no tests"),
        ("eval UO noise", f"AR(1) relative error SD 0.12, phi 0.5, 5 mL reading; same draws for every arm (seed {EVAL_NOISE_SEED})"),
        *[(f"analysis choice {i + 1}", c) for i, c in enumerate(choices)],
        *[(f"protocol deviation: {d[0]}", f"{d[1]} -> {d[2]}. {d[3]}") for d in DEVIATIONS],
        ("runtime s", round(time.time() - t0, 1)),
        ("python", platform.python_version()),
    ], columns=["item", "value"])

    with pd.ExcelWriter(out_xlsx) as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        primary.to_excel(xw, sheet_name="Primary_H1_H2", index=False)
        arm_summary(main).to_excel(xw, sheet_name="Arm_summary", index=False)
        secondary.to_excel(xw, sheet_name="Secondary_A4", index=False)
        e1.to_excel(xw, sheet_name="E1_A5_vs_A3", index=False)
        sens.to_excel(xw, sheet_name="Sens_schedule_titration", index=False)
        pd.DataFrame(r1).to_excel(xw, sheet_name="R1_parameters", index=False)
        pd.DataFrame(r23).to_excel(xw, sheet_name="R2_R3_noise_delay", index=False)
        pd.DataFrame(r4).to_excel(xw, sheet_name="R4_subgroups", index=False)
        pd.DataFrame(r5).to_excel(xw, sheet_name="R5_seeds", index=False)
        per_patient.to_excel(xw, sheet_name="Per_patient", index=False)
    (OUT / "results.json").write_text(json.dumps({"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "lock": lock_rec,
                                                  "hypotheses": h}, indent=2))
    os.chmod(out_xlsx, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    pd.set_option("display.width", 200)
    print(f"wrote {out_xlsx} in {time.time() - t0:.0f} s\n")
    print(primary[["hypothesis", "mean_diff", "ci_lo", "ci_hi", "mcse_patient", "mcse_seed", "pct_ppo_better", "met"]]
          .round(3).to_string(index=False))
    print(f"\noverall: {'SUPERIOR' if h['both_met'] else 'NOT superior'}\n")
    s = arm_summary(main)
    print(s.pivot(index="outcome", columns="arm", values="mean").round(2).to_string(), "\n")
    print(secondary[["comparison", "outcome", "mean_diff", "ci_lo", "ci_hi", "pct_ppo_better", "p_holm"]]
          .round(3).to_string(index=False), "\n")
    print(e1[["comparison", "outcome", "mean_diff", "ci_lo", "ci_hi"]].round(3).to_string(index=False), "\n")
    cols = ["analysis", "A4-A2 ttr_diff", "A4-A2 ttr_ci_lo", "A4-A2 vol24_diff", "A4-A2 vol24_ci_hi", "A4-A2 both_met",
            "A5-A3 ttr_diff", "A2 ttr", "A4 ttr", "A4 oliguric_h"]
    print(pd.DataFrame(r1 + r23 + r4 + r5)[cols].round(2).to_string(index=False))
    return out_xlsx


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", action="store_true", help="hash and write-protect the trained policies")
    ap.add_argument("--force", action="store_true", help="overwrite existing test results (not for normal use)")
    ap.add_argument("--third-opening-approved", action="store_true",
                    help="the investigators decided to open the test cohort a third time (run 3)")
    a = ap.parse_args(argv)
    if a.lock:
        print(json.dumps(lock(), indent=2))
    else:
        evaluate(force=a.force, third_opening_approved=a.third_opening_approved)


if __name__ == "__main__":
    main()
