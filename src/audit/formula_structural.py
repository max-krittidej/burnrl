"""Frozen projection rule in the protocol V5 simulator (logistic kidney, UO ceiling, no lag, fixed 30/70 loss split, iid UO noise).
The rule was not derived or tuned there. Own seed stream (key 7), not the test cohort."""
import sys, json; from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src" / "protocol_v5_sim"))
import numpy as np, importlib.util
import burnrl; assert "protocol_v5_sim" in burnrl.__file__
from burnrl.config import MASTER_SEED, ArmConfig, PopulationConfig, SimConfig
from burnrl.cohort import Population, draw_cohort
from burnrl.model import simulate
from burnrl.metrics import outcomes
src = (ROOT / "src/burnrl/rule_arm.py").read_text().replace("from .", "from burnrl.")
ns = {"__name__": "rule_arm"}; import types; m = types.ModuleType("rule_arm"); sys.modules["rule_arm"] = m; exec(compile(src, "rule_arm", "exec"), m.__dict__)
d = json.loads((ROOT / "src/protocol_v5_sim/calibrated.json").read_text())
fs = SimConfig.__dataclass_fields__; fp = PopulationConfig.__dataclass_fields__
cfg = SimConfig(**{k: v for k, v in d["sim"].items() if k in fs}); pc = PopulationConfig(**{k: v for k, v in d["population"].items() if k in fp})
rng = lambda k: np.random.default_rng(np.random.SeedSequence(MASTER_SEED, spawn_key=(k,)))
pop = Population.from_draws(draw_cohort(500, rng(7), pc), pc)
def boot(x, r=np.random.default_rng(1)):
    b = x[r.integers(0, len(x), (2000, len(x)))].mean(1); return np.quantile(b, [.025, .975])
res = {}
for sd in (.05, .15):
    R = {n: outcomes(simulate(pop, a, cfg, uo_noise_sd=sd, rng=rng(70)), pop, cfg) for n, a in
         {"A2": m.Level(4.), "A3": m.Level(2.), "P12": m.Level(4., .12), "Pproj": m.ProjectedUO(4.), "Bproj": m.ProjectedUO(2.)}.items()}
    res[str(sd)] = {n: {k: float(o[k].mean()) for k in ("ttr", "vol24", "oliguric_h", "over_h")} for n, o in R.items()}
    for a, b in (("Pproj", "A2"), ("Bproj", "A3"), ("Pproj", "P12")):
        x = R[a]["ttr"] - R[b]["ttr"]; lo, hi = boot(x); res[str(sd)][f"{a}-{b} ttr"] = [float(x.mean()), float(lo), float(hi)]
(ROOT / "runs/formula_distillation/structural.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
