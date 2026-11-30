import numpy as np
from burnrl.arms import OpenLoop, standard_arms, formula_rate
from burnrl.cohort import Population, cohort
from burnrl.env import load_calibrated
from burnrl.model import simulate
cfg, popcfg, armcfg = load_calibrated()
pop = Population.from_draws(cohort("validation", 200), popcfg)
A1 = OpenLoop(4.0, armcfg)
base = simulate(pop, A1, cfg)
class Cut(OpenLoop):
    def next_rate(self, h, t, uo, rate, pop, cfg):
        r = super().next_rate(h, t, uo, rate, pop, cfg)
        return r * 0.5 if 12 <= t < 16 else r
cut = simulate(pop, Cut(4.0, armcfg), cfg)
# hours covering [12,13),[13,14),[14,15) post burn -> index t-1
i = [11, 12, 13]
fell = ((cut["uo"][:, i] <= 0.9 * base["uo"][:, i]).any(1))
print(f"T1 UO >=10% below within 1-3 h of a 50% cut at 12 h: {100*fell.mean():.1f}% (need >=95%)")
worst = 0
for name, arm in standard_arms(armcfg).items():
    r = simulate(pop, arm, cfg); uo = r["uo"]; rate = r["rate"]; n = 0
    for k in range(len(pop)):
        for s in range(cfg.n_hours - 6):
            if np.all(np.abs(np.diff(uo[k, s:s+7])) < 0.01) and rate[k, s:s+7].max() / rate[k, s:s+7].min() >= 1.3: n += 1; break
    print(f"T2 {name}: patients with a 6-h UO plateau while rate changes >=30%: {n}/200")
    worst = max(worst, np.abs(r["mass_err"]).max() / rate.sum(1).min())
class Double(OpenLoop):
    def next_rate(self, h, t, uo, rate, pop, cfg):
        return formula_rate(t, 8.0 if t < 24 else 4.0, pop, cfg, self.arm) if t < 24 else super().next_rate(h, t, uo, rate, pop, cfg)
    def initial_rate(self, pop, cfg): return formula_rate(cfg.t_start, 8.0, pop, cfg, self.arm)
d = simulate(pop, Double(4.0, armcfg), cfg)
print(f"T3 2x Parkland: {100*(d['uo'].max(1) > 2).mean():.1f}% reach UO > 2 (max {d['uo'].max():.2f}); NB rate cap {cfg.rate_max} limits the 'double'")
an = base["uo"] < 0.1
run6 = np.array([max((len(s) for s in ''.join('1' if x else '0' for x in row).split('0')), default=0) >= 6 for row in an])
print(f"T4 Parkland open-loop, anuria (<0.1) >=6 consecutive h: {100*run6.mean():.1f}% (need <5%)")
print(f"T5 mass balance worst |err|/input: {100*worst:.2e}%")
day2 = base["t_start"] >= 24
print(f"   day-2 A1 (1.5 mL/kg/h): median UO {np.median(base['uo'][:, day2]):.2f}; V1 falls on day 2 in {100*(base['v1'][:,-1] < base['v1'][:, 23]).mean():.0f}% (T6)")
