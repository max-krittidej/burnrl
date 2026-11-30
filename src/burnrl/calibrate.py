"""Calibration and pattern-oriented validation (protocol §3.3, Table 3).

Grid search over (k0_median, theta) on the 500-patient calibration cohort
(seed range "calibration") under A2, as protocol V5 §3.3 says; k_leak,0 log-SD
stays at 0.25 (Table 2). Grid points are ranked by how many of the pre-specified
calibration criteria they meet (C1: median within +/-15 % and IQR overlap; C2:
5-50 % above 6 mL/kg/%TBSA), then by squared relative error of the median vs 3.2.
Then runs A1-A3 (+ Brooke open-loop for S3) at the best point and scores C1, C2,
S1-S4. The share of patients whose V1 falls below 50 % of baseline under A2 is
reported (descriptive, not a constraint).

    python -m burnrl.calibrate [--out runs/run3_combined/calibration]

Writes calibration.xlsx and calibrated.json (the parameters later stages load).
"""
from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import __doc__ as pkg_doc
from .arms import ARM_LABELS, OpenLoop, standard_arms
from .cohort import Population, cohort
from .config import DEVIATIONS, MASTER_SEED, OUTPUTS, SEED_RANGES, ArmConfig, PopulationConfig, SimConfig
from .metrics import outcomes
from .model import simulate

TARGET = {"median": 3.2, "q1": 1.9, "q3": 4.7}  # Aigner 2025, n = 2,235
N_CAL = 500

V1_FLOOR_PCT = 50.0  # reported only (descriptive plausibility figure)

GRID = {
    "k0_median": np.round(np.geomspace(0.05, 1.0, 32), 4),
    "theta": np.round(np.arange(0.80, 1.1001, 0.0125), 4),
}


def vol24_quartiles(v: np.ndarray) -> dict:
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {"q1": q1, "median": med, "q3": q3}


def loss(q: dict) -> float:
    """Squared relative error of the median (the C1 target)."""
    return ((q["median"] - TARGET["median"]) / TARGET["median"]) ** 2


def c1_pass(q: dict) -> bool:
    med_err = (q["median"] - TARGET["median"]) / TARGET["median"]
    return abs(med_err) <= 0.15 and q["q1"] <= TARGET["q3"] and q["q3"] >= TARGET["q1"]


def c2_pass(p_gt6: float) -> bool:
    return 0.05 <= p_gt6 <= 0.50


def run_grid(draws, cfg: SimConfig, base: PopulationConfig, arm) -> pd.DataFrame:
    rows = []
    for k0, th in itertools.product(GRID["k0_median"], GRID["theta"]):
        pc = base.with_(k0_median=float(k0), theta=float(th))
        pop = Population.from_draws(draws, pc)
        o = outcomes(simulate(pop, arm, cfg), pop, cfg)
        q = vol24_quartiles(o["vol24"])
        rows.append({"k0_median": k0, "theta": th, **q,
                     "iqr_width": q["q3"] - q["q1"], "p_gt6": o["gt6"].mean(),
                     "min_v1_pct": o["min_v1_pct"].min(), "p_v1_below_floor": (o["min_v1_pct"] < V1_FLOOR_PCT).mean(),
                     "ttr_mean": o["ttr"].mean(), "loss": loss(q)})
    g = pd.DataFrame(rows)
    g["C1"] = [c1_pass(r) for r in g[["q1", "median", "q3"]].to_dict("records")]
    g["C2"] = g["p_gt6"].map(c2_pass)
    g["n_criteria_met"] = g["C1"].astype(int) + g["C2"].astype(int)
    # Most calibration criteria met first, then smallest median error; row 0 is the fit.
    return g.sort_values(["n_criteria_met", "loss"], ascending=[False, True]).reset_index(drop=True)


def at_grid_edge(best) -> list[str]:
    return [p for p in GRID if best[p] in (GRID[p].min(), GRID[p].max())]


def checks(res: dict, pop: Population) -> pd.DataFrame:
    a1, a2, bol = res["A1"], res["A2"], res["B_OL"]
    q = vol24_quartiles(a2["vol24"])
    rows = []

    med_err = (q["median"] - TARGET["median"]) / TARGET["median"]
    rows.append(("C1", "Median 24-h volume, A2 (mL/kg/%TBSA)", "3.2 (IQR 1.9-4.7)",
                 f"{q['median']:.2f} (IQR {q['q1']:.2f}-{q['q3']:.2f}); error {100 * med_err:+.1f}%",
                 "median within +/-15% and IQRs overlap", c1_pass(q)))

    p6 = a2["gt6"].mean()
    rows.append(("C2", "Share with 24-h volume > 6 mL/kg/%TBSA, A2", "5-50%",
                 f"{100 * p6:.1f}%", "between 5% and 50%", c2_pass(p6)))

    slope = np.polyfit(pop.tbsa, a2["vol24_mlkg"], 1)[0]
    slope_norm = np.polyfit(pop.tbsa, a2["vol24"], 1)[0]
    rows.append(("S1", "24-h volume (mL/kg) rises with %TBSA, A2", "slope > 0",
                 f"{slope:.2f} mL/kg per %TBSA (per-%TBSA volume: {slope_norm:+.4f})", "slope > 0", slope > 0))

    inh = pop.inh == 1
    ratio = np.median(a2["vol24"][inh]) / np.median(a2["vol24"][~inh])
    rows.append(("S2", "Inhalation injury needs more fluid, A2", "ratio > 1",
                 f"median ratio {ratio:.2f} (n inh = {inh.sum()})", "ratio > 1", ratio > 1))

    big = pop.tbsa >= 40
    b_ol, p_ol = bol["oliguric_h_1_12"][big].mean(), a1["oliguric_h_1_12"][big].mean()
    share = (bol["oliguric_h_1_12"][big] > 0).mean()
    rows.append(("S3", "Brooke 2 mL/kg/% without titration -> early oliguria, TBSA >= 40", "more than Parkland open-loop",
                 f"oliguric h in hours 1-12: Brooke OL {b_ol:.2f} vs Parkland OL {p_ol:.2f}; "
                 f"{100 * share:.0f}% of Brooke OL have >= 1 h", "Brooke OL > Parkland OL", b_ol > p_ol))

    m1, m2 = a1["peak_v2"].mean(), a2["peak_v2"].mean()
    paired = (a1["peak_v2"] > a2["peak_v2"]).mean()
    rows.append(("S4", "Parkland open-loop gives higher peak V2 than Parkland + titration", "A1 > A2",
                 f"mean {m1:.1f} vs {m2:.1f} mL/kg; A1 > A2 in {100 * paired:.0f}% of patients",
                 "mean A1 > A2", m1 > m2))
    chk = pd.DataFrame(rows, columns=["id", "target", "reference", "result", "pass_criterion", "pass"])
    below = (a2["min_v1_pct"] < V1_FLOOR_PCT).mean()
    info = pd.DataFrame([("D1 (descriptive)", f"Share of patients with V1 < {V1_FLOOR_PCT:.0f}% of baseline, A2",
                          "not a protocol check", f"{100 * below:.1f}% (lowest V1 {a2['min_v1_pct'].min():.0f}%)",
                          "none", None)], columns=chk.columns)
    return pd.concat([chk, info], ignore_index=True)


def summarise(res: dict) -> pd.DataFrame:
    rows = []
    for arm, o in res.items():
        for k, v in o.items():
            v = np.asarray(v, float)
            rows.append({"arm": arm, "label": ARM_LABELS[arm], "outcome": k, "mean": v.mean(),
                         "sd": v.std(ddof=1), "q1": np.percentile(v, 25), "median": np.median(v),
                         "q3": np.percentile(v, 75), "min": v.min(), "max": v.max()})
    return pd.DataFrame(rows)


def near_optimal(grid: pd.DataFrame, tol: float = 0.01) -> pd.DataFrame:
    """Parameter ranges among grid points with loss <= best + tol (identifiability check)."""
    ok = grid[grid["n_criteria_met"] == grid["n_criteria_met"].max()]
    g = ok[ok["loss"] <= ok["loss"].min() + tol]
    return pd.DataFrame([{"param": p, "best": ok.iloc[0][p], "min_near_opt": g[p].min(),
                          "max_near_opt": g[p].max(), "n_points": len(g), "loss_tol": tol}
                         for p in GRID])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUTPUTS / "calibration"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg, base, armcfg = SimConfig(), PopulationConfig(), ArmConfig()
    draws = cohort("calibration", N_CAL)
    arms = standard_arms(armcfg)

    t0 = time.time()
    grid = run_grid(draws, cfg, base, arms["A2"])
    best = grid.iloc[0]
    edge = at_grid_edge(best)
    if edge:
        print(f"WARNING: best point is on the grid edge for {edge}; widen GRID")
    fitted = base.with_(k0_median=float(best.k0_median), theta=float(best.theta))
    print(f"grid: {len(grid)} points in {time.time() - t0:.1f}s; best "
          f"k0={fitted.k0_median} logsd={fitted.k0_logsd} (fixed) theta={fitted.theta} loss={best.loss:.4f} "
          f"criteria met {int(best.n_criteria_met)}/2 ({int((grid['n_criteria_met'] == 2).sum())} points meet both)")

    pop = Population.from_draws(draws, fitted)
    run = {**arms, "B_OL": OpenLoop(armcfg.brooke_ml_kg_pct, armcfg)}
    recs = {a: simulate(pop, arm, cfg) for a, arm in run.items()}
    res = {a: outcomes(r, pop, cfg) for a, r in recs.items()}
    chk = checks(res, pop)
    print(chk[["id", "result", "pass"]].to_string(index=False))

    # Per-patient table
    cohort_df = pd.DataFrame({"id": pop.ids, "weight_kg": pop.weight, "tbsa": pop.tbsa, "inh": pop.inh.astype(int),
                              "k_leak0": pop.k0, "tau_h": pop.tau, "k_renal": pop.k_renal,
                              "evap_ml_kg_h": pop.evap})
    for a in ("A1", "A2", "A3"):
        for k, v in res[a].items():
            cohort_df[f"{a}_{k}"] = v

    # Hourly trajectories for 6 patients spread over TBSA, all arms
    order = np.argsort(pop.tbsa)
    pick = order[np.linspace(0, len(order) - 1, 6).round().astype(int)]
    hourly = []
    for a in ("A1", "A2", "A3"):
        r = recs[a]
        for i in pick:
            for h in range(cfg.n_hours):
                hourly.append({"id": pop.ids[i], "tbsa": round(pop.tbsa[i], 1), "arm": a,
                               "hour_after_injury": r["t_start"][h], "rate_ml_kg_h": r["rate"][i, h],
                               "uo_ml_kg_h": r["uo"][i, h], "v1_pct_baseline": 100 * r["v1"][i, h] / cfg.v1_0,
                               "v2_ml_kg": r["v2"][i, h]})

    run_info = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "protocol": "Burn_RL_InSilico_Protocol.docx V5 (21 Nov 2026)",
        "package": pkg_doc.strip(),
        "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
        "platform": platform.platform(),
        "master_seed": MASTER_SEED, "seed_range": f"calibration ({SEED_RANGES['calibration']})", "n": N_CAL,
        "run": "run 2, strict protocol V5 (run 1 with deviations archived in runs/run1_with_deviations/)",
        "grid_points": len(grid), "points_meeting_C1_and_C2": int((grid["n_criteria_met"] == 2).sum()),
        "ranking": "number of calibration criteria met (C1, C2), then squared relative median error",
        "best_on_grid_edge": edge,
        "grid": {k: [float(x) for x in v] for k, v in GRID.items()},
        "targets": TARGET,
    }
    calibrated = {"run": run_info, "sim": cfg.as_dict(), "population": fitted.as_dict(), "arms": asdict(armcfg),
                  "checks": {r.id: bool(r["pass"]) for _, r in chk.iterrows() if r["pass"] is not None}}
    (out / "calibrated.json").write_text(json.dumps(calibrated, indent=2))

    readme = pd.DataFrame([(k, json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in run_info.items()]
                          + [(f"sim.{k}", v) for k, v in cfg.as_dict().items()]
                          + [(f"population.{k}", v) for k, v in fitted.as_dict().items()]
                          + [(f"arms.{k}", v) for k, v in asdict(armcfg).items()],
                          columns=["key", "value"])
    dev = pd.DataFrame(DEVIATIONS, columns=["item", "protocol_V5", "this_run", "reason"])
    with pd.ExcelWriter(out / "calibration.xlsx") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        dev.to_excel(xw, sheet_name="Deviations", index=False)
        chk.to_excel(xw, sheet_name="Checks", index=False)
        near_optimal(grid).to_excel(xw, sheet_name="Identifiability", index=False)
        grid.to_excel(xw, sheet_name="Calibration_grid", index=False)
        cohort_df.to_excel(xw, sheet_name="Cohort_500", index=False)
        summarise(res).to_excel(xw, sheet_name="Summary_by_arm", index=False)
        pd.DataFrame(hourly).to_excel(xw, sheet_name="Hourly_examples", index=False)
    print(f"wrote {out / 'calibration.xlsx'} and {out / 'calibrated.json'}")
    return 0 if chk["pass"].dropna().astype(bool).all() else 1


if __name__ == "__main__":
    sys.exit(main())
