"""Held-out evaluation of the rules derived from the PPO policies. Exploratory, post hoc.

    PYTHONPATH=src python src/audit/formula_distillation.py

Derivation: spawn key 6 (500 patients); held-out: spawn key 7 (500 patients). Neither is the test cohort (key 3),
which is NOT opened here. The rule, its constants and this list of analyses were fixed (FROZEN.json) before key 7 was simulated.
"""
import json, sys, hashlib, datetime
from pathlib import Path
import numpy as np, pandas as pd
from stable_baselines3 import PPO
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from burnrl.cohort import Population, draw_cohort
from burnrl.config import MASTER_SEED, OUTPUTS, PopulationConfig
from burnrl.env import load_calibrated
from burnrl.evaluate import boot_ci
from burnrl.metrics import outcomes
from burnrl.model import simulate
from burnrl.ppo_arm import PPOArm
from burnrl.rule_arm import Level, ProjectedUO
OUT = ROOT / "runs" / "formula_distillation"; OUT.mkdir(exist_ok=True)
cfg, pc, ac = load_calibrated()
rng = lambda k: np.random.default_rng(np.random.SeedSequence(MASTER_SEED, spawn_key=(k,)))
FROZ = OUT / "FROZEN.json"
if not FROZ.exists():
    FROZ.write_text(json.dumps({"frozen": datetime.datetime.now().isoformat(timespec="seconds"),
        "rule": "P = UO + 3*(UO-UO_prev); P<0.5 +10%; P>1.0 -20%; else hold", "level_tuned_step": 0.12,
        "volume_formula_mL_per_kg_24h": "60 + 1.7*TBSA (PPO from Parkland start, derivation cohort fit 61.4 + 1.67*TBSA)",
        "derivation_key": 6, "heldout_key": 7, "n": 500,
        "sha256_rule_arm": hashlib.sha256((ROOT / "src/burnrl/rule_arm.py").read_bytes()).hexdigest()}, indent=1))
draws = draw_cohort(500, rng(7), pc, prefix="HO"); pop = Population.from_draws(draws, pc)
models = [PPO.load(OUTPUTS / "ppo" / f"seed{s}" / "final.zip", device="cpu") for s in range(5)]
KEYS = ("ttr", "vol24", "vol48", "oliguric_h", "over_h", "peak_v2", "min_v1_pct", "rate_changes")
def run(arm, p=pop, c=cfg, **kw): return outcomes(simulate(p, arm, c, rng=rng(70), **kw), p, c)
def ppo(st, p=pop, c=cfg, **kw):
    os = [run(PPOArm(m, st, ac), p, c, **kw) for m in models]
    return {k: np.mean([o[k] for o in os], axis=0) for k in KEYS}
def arms(p=pop, c=cfg, with_ppo=True, **kw):
    r = {"A2 Parkland, level 20%": run(Level(4.), p, c, **kw), "A3 Brooke, level 20%": run(Level(2.), p, c, **kw),
         "Parkland, level 12% (tuned)": run(Level(4., .12), p, c, **kw), "Brooke, level 12% (tuned)": run(Level(2., .12), p, c, **kw),
         "Parkland, projection": run(ProjectedUO(4.), p, c, **kw), "Brooke, projection": run(ProjectedUO(2.), p, c, **kw)}
    if with_ppo: r["A4 Parkland, PPO"] = ppo(4., p, c, **kw); r["A5 Brooke, PPO"] = ppo(2., p, c, **kw)
    return r
main = arms()
tab = pd.DataFrame({n: {k: o[k].mean() for k in KEYS} for n, o in main.items()}).T
def diff(a, b, k, R=main):
    d = R[a][k] - R[b][k]; lo, hi = boot_ci(d); return dict(contrast=f"{a} - {b}", outcome=k, mean=d.mean(), lo=lo, hi=hi)
pairs = [("Parkland, projection", "A2 Parkland, level 20%"), ("Parkland, projection", "Parkland, level 12% (tuned)"),
         ("Brooke, projection", "A3 Brooke, level 20%"), ("A4 Parkland, PPO", "Parkland, projection"), ("A5 Brooke, PPO", "Brooke, projection"),
         ("Parkland, projection", "Brooke, projection")]
D = pd.DataFrame([diff(a, b, k) for a, b in pairs for k in KEYS])
sc = {"Main": (pop, cfg, {})}
sc["UO error x2"] = (pop, cfg, dict(obs_sigma=.24)); sc["UO error x4"] = (pop, cfg, dict(obs_sigma=.48)); sc["UO delayed 1 h"] = (pop, cfg, dict(obs_delay=1))
for f in (.7, 1.3):
    for k in ("k0", "tau", "k_renal"): sc[f"{k} x{f}"] = (pop.scaled(**{k: f}), cfg, {})
sc["Rate cap 20"] = (pop, cfg.with_(rate_max=20.), {})
g = pd.read_excel(OUTPUTS / "calibration" / "calibration.xlsx", sheet_name="Calibration_grid")
for th in (.80, .85, .90, 1.0, 1.05, 1.10):
    q = g[np.isclose(g.theta, th)].sort_values(["n_criteria_met", "loss"], ascending=[False, True]).iloc[0]
    sc[f"theta {th:.2f}, k0 {q.k0_median:.3f}"] = (Population.from_draws(draws, pc.with_(theta=th, k0_median=float(q.k0_median))), cfg, {})
for lo, hi in ((20, 40), (40, 60), (60, 70)):
    i = np.where((draws.tbsa >= lo) & (draws.tbsa < hi))[0]; sc[f"TBSA {lo}-{hi}"] = (Population.from_draws(draws.subset(i), pc), cfg, {})
rows = []
for n, (p, c, kw) in sc.items():
    R = arms(p, c, with_ppo=True, **kw)
    for k in ("ttr", "vol24"):
        rows.append({"scenario": n, "outcome": k, **{a: o[k].mean() for a, o in R.items()},
                     **{"proj-A2": (x := diff("Parkland, projection", "A2 Parkland, level 20%", k, R))["mean"], "lo": x["lo"], "hi": x["hi"]}})
S = pd.DataFrame(rows)
v = main["A4 Parkland, PPO"]["vol24"] * pop.tbsa
X = np.c_[np.ones(500), pop.tbsa]; b = np.linalg.lstsq(X, v, rcond=None)[0]
need = {"fit_heldout": b.tolist(), "MAE 60+1.7T": float(abs(v - 60 - 1.7 * pop.tbsa).mean()),
        "MAE 2T": float(abs(v - 2 * pop.tbsa).mean()), "MAE 3T": float(abs(v - 3 * pop.tbsa).mean()), "MAE 2.92T (best proportional, derivation)": float(abs(v - 2.92 * pop.tbsa).mean()),
        "MAE 4T": float(abs(v - 4 * pop.tbsa).mean()), "per%TBSA": {f"{lo}-{hi}": float((v / pop.tbsa)[(pop.tbsa >= lo) & (pop.tbsa < hi)].mean()) for lo, hi in ((20, 40), (40, 60), (60, 70))}}
with pd.ExcelWriter(OUT / "heldout_results.xlsx") as w:
    tab.to_excel(w, sheet_name="Arms"); D.to_excel(w, sheet_name="Paired", index=False); S.to_excel(w, sheet_name="Scenarios", index=False)
    pd.Series(need).to_excel(w, sheet_name="Volume_need")
(OUT / "volume_need.json").write_text(json.dumps(need, indent=1))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(tab.round(2)); print(D[D.outcome.isin(["ttr", "vol24", "min_v1_pct", "oliguric_h", "over_h", "peak_v2"])].round(2).to_string()); print(S.round(2).to_string()); print(json.dumps(need, indent=1))
