"""Blinded face-validation packet from run 3 (protocol 3.4).

    python -m burnrl.face_validation build
    python -m burnrl.face_validation score RETURNED_FORM.xlsx

20 cases = 20 different virtual patients (seed range 5), 4 per arm, each shown under ONE arm:
A1-A3 (formula) and A4-A5 (locked PPO). Every arm has at least one patient in each %TBSA stratum.
Patients, arm assignment, PPO seed and case order are random with a fixed seed. Nothing is selected or
rejected on how a trajectory looks, and `build` refuses to run twice. The test cohort is not used.

face_validation/send_to_rater/         plots PDF + blank form (no arm, no pass criterion)
face_validation/PRIVATE_do_not_send/   key, hourly data, checksums of the two rater files
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd

from .arms import standard_arms
from .cohort import Population, cohort
from .config import MASTER_SEED, RUN
from .env import load_calibrated
from .evaluate import PPO_DIR, ROOT, verify_lock
from .metrics import outcomes
from .model import simulate
from .ppo_arm import PPOArm

OUT = ROOT / "face_validation"
SEND, PRIVATE = OUT / "send_to_rater", OUT / "PRIVATE_do_not_send"
KEY = PRIVATE / "KEY_face_validation.xlsx"
PDF = SEND / "FaceValidation_Plots.pdf"
FORM = SEND / "FaceValidation_RatingForm.xlsx"
TEMPLATE = ROOT / "src" / "reference_sim" / "FaceValidation_RatingForm_20261123_V1_claude.xlsx"

ARMS = ["A1", "A2", "A3", "A4", "A5"]
PPO_ARMS = {"A4": 4.0, "A5": 2.0}
STRATA = {"20-39": (20, 40), "40-59": (40, 60), "60-70": (60, 70.0001)}
N_POOL = 200
NOISE_SEED = 50
SHEET = "แบบให้คะแนน"
DIMS = {"D1_urine_response": 7, "D2_total_volume": 8, "D3_rate_pattern": 9}  # form columns


def allocate(tbsa, rng) -> pd.DataFrame:
    """20 rows (pool index, arm, stratum, ppo_seed), in random case order."""
    names = list(STRATA)
    slots = [(a, s) for a in ARMS for s in names]  # one per arm x stratum
    extra = names * 2  # 5 more, strata 2/2/1
    slots += list(zip(rng.permutation(ARMS), extra[:5]))
    picks = {}
    for s, (lo, hi) in STRATA.items():
        need = sum(x[1] == s for x in slots)
        picks[s] = list(rng.choice(np.where((tbsa >= lo) & (tbsa < hi))[0], need, replace=False))
    rows = [{"pool_idx": int(picks[s].pop()), "arm": str(a), "stratum": s} for a, s in slots]
    df = pd.DataFrame(rows)
    df["ppo_seed"] = -1
    for a in PPO_ARMS:
        df.loc[df.arm == a, "ppo_seed"] = rng.choice(5, 4, replace=False)
    return df.iloc[rng.permutation(len(df))].reset_index(drop=True)


def run_cases():
    from stable_baselines3 import PPO

    verify_lock()
    cfg, popcfg, armcfg = load_calibrated()
    pool = cohort("face_validation", N_POOL)
    rng = np.random.default_rng(np.random.SeedSequence(MASTER_SEED, spawn_key=(5, 1)))
    df = allocate(pool.tbsa, rng)
    d = pool.subset(df.pool_idx.to_numpy())
    pop = Population.from_draws(d, popcfg)
    arms = dict(standard_arms(armcfg))
    for a, s in {(r.arm, r.ppo_seed) for r in df.itertuples() if r.arm in PPO_ARMS}:
        arms[f"{a}_{s}"] = PPOArm(PPO.load(PPO_DIR / f"seed{s}" / "final", device="cpu"), PPO_ARMS[a], armcfg)
    res = {}
    for k, arm in arms.items():
        rec = simulate(pop, arm, cfg, rng=np.random.default_rng(NOISE_SEED))
        res[k] = (rec, outcomes(rec, pop, cfg))
    key, hourly = [], []
    for i, r in df.iterrows():
        rec, o = res[r.arm if r.arm not in PPO_ARMS else f"{r.arm}_{r.ppo_seed}"]
        case = f"FV-{i + 1:02d}"
        key.append({"case": case, "arm": r.arm, "group": "RL" if r.arm in PPO_ARMS else "non-RL",
                    "ppo_seed": r.ppo_seed if r.arm in PPO_ARMS else None, "stratum": r.stratum,
                    "pool_patient": f"pool-{r.pool_idx + 1:03d}", "age": d.age[i], "male": d.male[i],
                    "weight": d.weight[i], "tbsa": d.tbsa[i], "inh": d.inh[i],
                    **{k: float(o[k][i]) for k in ("ttr", "vol24", "vol48", "oliguric_h", "over_h", "peak_v2",
                                                   "min_v1_pct", "rate_changes")}})
        for h in range(cfg.n_hours):
            hourly.append({"case": case, "arm": r.arm, "from_h": rec["t_start"][h], "rate": rec["rate"][i, h],
                           "uo_true": rec["uo"][i, h], "uo_measured": rec["uo_obs"][i, h],
                           "cum_ml_kg_tbsa": rec["rate"][i, :h + 1].sum() / d.tbsa[i],
                           "v1_pct": 100 * rec["v1"][i, h] / cfg.v1_0, "v2": rec["v2"][i, h]})
    return pd.DataFrame(key), pd.DataFrame(hourly), cfg


def plots(key, hourly, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    ink, grid, band = "#1a1a1a", "#e6e6e6", "#dcdcdc"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    # same axes on every page, so no page stands out by its scale
    top = {"rate": cfg.rate_max * 1.06, "uo": hourly.uo_measured.max() * 1.06, "cum": hourly.cum_ml_kg_tbsa.max() * 1.06}
    with PdfPages(PDF, metadata={"Title": "Face validation plots", "Author": "", "Creator": "", "Producer": "",
                                 "CreationDate": None}) as pdf:
        for r in key.itertuples():
            h = hourly[hourly.case == r.case]
            t0, t1 = h.from_h.to_numpy(), h.from_h.to_numpy() + 1
            fig, ax = plt.subplots(3, 1, figsize=(6.6, 7.6), sharex=True)
            fig.suptitle(f"{r.case}  |  Age {r.age:.0f} y  |  {'Male' if r.male else 'Female'}  |  BW {r.weight:.0f} kg  |  "
                         f"TBSA {r.tbsa:.0f}%  |  Inhalation injury: {'Yes' if r.inh else 'No'}", fontweight="bold", fontsize=10)
            ax[0].stairs(h.rate, np.r_[t0, t1[-1]], color=ink, lw=1.8, baseline=None)
            ax[0].set_ylabel("Infusion rate\n(mL/kg/h)")
            ax[0].set_ylim(0, top["rate"])
            ax[1].axhspan(cfg.uo_lo, cfg.uo_hi, color=band, lw=0, zorder=0, label="Target 0.5–1.0")
            ax[1].plot(t1, h.uo_measured, color=ink, lw=1.6, marker="o", ms=3)
            ax[1].set_ylabel("Urine output, measured\n(mL/kg/h)")
            ax[1].set_ylim(-0.03, top["uo"])
            ax[1].legend(loc="upper right", frameon=False)
            ax[2].plot(np.r_[t0[0], t1], np.r_[0, h.cum_ml_kg_tbsa], color=ink, lw=1.8)
            ax[2].axvline(24, color="#777777", lw=0.8, ls=":")
            ax[2].text(24.4, 0.04 * top["cum"], "24 h", color="#555555")
            ax[2].set_ylabel("Cumulative fluid\n(mL/kg/%TBSA)")
            ax[2].set_ylim(0, top["cum"])
            ax[2].set_xlabel("Hours after burn (resuscitation starts at 1 h)")
            ax[2].set_xlim(0, 49)
            ax[2].set_xticks(range(0, 49, 6))
            for a in ax:
                a.grid(color=grid, lw=0.7)
                a.set_axisbelow(True)
            fig.align_ylabels(ax)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def form(key):
    """Blank form from the existing Thai template: old cases, scores and pass criterion removed."""
    import openpyxl

    wb = openpyxl.load_workbook(TEMPLATE)
    for ws in list(wb):
        if ws.title not in ("คำชี้แจง", SHEET):
            del wb[ws.title]
    for row in wb["คำชี้แจง"].iter_rows():
        for c in row:
            if c.value and str(c.value).startswith("เกณฑ์ผ่าน"):
                c.value = None
    ws = wb[SHEET]
    for i, r in enumerate(key.itertuples(), start=2):
        vals = [r.case, round(r.age), "Male" if r.male else "Female", round(r.weight), round(r.tbsa),
                "Yes" if r.inh else "No", None, None, None, None]
        for j, v in enumerate(vals, start=1):
            ws.cell(i, j).value = v
    for row in ws.iter_rows(min_row=22):
        for c in row:
            c.value = None
    ws["A23"] = "ชื่อผู้ประเมิน / วันที่:"
    for c in ws._cells.values():
        c.comment = None
    wb.active = 0
    wb.properties.creator = wb.properties.lastModifiedBy = ""
    wb.properties.title = wb.properties.description = wb.properties.keywords = None
    wb.save(FORM)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build():
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists; the packet is built once so the key cannot drift.")
    key, hourly, cfg = run_cases()
    SEND.mkdir(parents=True)
    PRIVATE.mkdir()
    plots(key, hourly, cfg)
    form(key)
    readme = pd.DataFrame([
        ("INVESTIGATORS ONLY", "Contains the arm key. Do not send to the rater."),
        ("created", time.strftime("%Y-%m-%dT%H:%M:%S")), ("run", RUN),
        ("arms", "A1 Parkland open-loop; A2 Parkland + titration; A3 Brooke + titration; A4 PPO from Parkland rate; A5 PPO from Brooke rate"),
        ("patients", f"seed range 5 (face_validation), random from a pool of {N_POOL}, stratified by %TBSA; test cohort not used"),
        ("blinding", f"random arm, PPO seed and case order: SeedSequence({MASTER_SEED}, spawn_key=(5, 1)); none rejected; noise seed {NOISE_SEED}"),
        ("scoring (fixed before rating)", "protocol 3.4 over all 20 cases, per dimension; RL and non-RL subsets are descriptive"),
        ("sha256 plots", sha(PDF)), ("sha256 form as sent", sha(FORM)),
        ("calibration k0_median, theta", json.dumps([load_calibrated()[1].k0_median, load_calibrated()[1].theta])),
    ], columns=["item", "value"])
    with pd.ExcelWriter(KEY) as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        key.to_excel(xw, sheet_name="Key", index=False)
        hourly.to_excel(xw, sheet_name="Hourly", index=False)
    KEY.chmod(0o444)
    print(f"wrote {OUT}")


def score(path, out=None):
    import openpyxl

    ws = openpyxl.load_workbook(path, data_only=True)[SHEET]
    rows = [{"case": ws.cell(i, 1).value, **{d: ws.cell(i, c).value for d, c in DIMS.items()}, "comment": ws.cell(i, 10).value}
            for i in range(2, 22)]
    rat = pd.DataFrame(rows)
    bad = [(r["case"], d) for r in rows for d in DIMS if r[d] not in (1, 2, 3, 4, 5)]
    if bad:
        raise SystemExit(f"missing or invalid ratings: {bad}")
    key = pd.read_excel(KEY, sheet_name="Key")
    if sorted(rat.case) != sorted(key.case):
        raise SystemExit("the form's cases do not match the key")
    m = rat.merge(key[["case", "arm", "group", "ppo_seed", "stratum"]], on="case", validate="one_to_one")
    groups = {"All 20 (protocol)": m, **{f"{g} (descriptive)": x for g, x in m.groupby("group")},
              **{f"{a} (descriptive)": x for a, x in m.groupby("arm")}}
    summ = pd.DataFrame([{"set": g, "dimension": d, "n": len(x), "median": x[d].median(), "pct_ge3": 100 * (x[d] >= 3).mean(),
                          "meets_protocol_criterion": ("yes" if x[d].median() >= 4 and (x[d] >= 3).mean() >= 0.8 else "no")
                          if g.startswith("All") else ""}
                         for g, x in groups.items() for d in DIMS])
    out = out or PRIVATE / f"SCORED_{time.strftime('%Y%m%d_%H%M%S')}.xlsx"
    with pd.ExcelWriter(out) as xw:
        summ.to_excel(xw, sheet_name="Summary", index=False)
        m.to_excel(xw, sheet_name="Unblinded", index=False)
    print(summ.round(1).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "score"])
    ap.add_argument("form", nargs="?")
    a = ap.parse_args()
    build() if a.cmd == "build" else score(a.form)
