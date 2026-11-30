import numpy as np
from pathlib import Path
from stable_baselines3 import PPO
from burnrl.arms import OpenLoop, Titrated, standard_arms
from burnrl.cohort import Population, cohort
from burnrl.env import load_calibrated, reward
from burnrl.config import RLConfig
from burnrl.model import simulate, BatchSim
from burnrl.ppo_arm import PPOArm
from burnrl.train import run_arms
cfg,pc,ac=load_calibrated()
def t4(c,p):
    u=simulate(p,OpenLoop(4.0,ac),c)["uo"]<.1
    return 100*np.mean([max(map(len,''.join('01'[int(x)] for x in r).split('0')))>=6 for r in u]), 100*u[:,:23].mean()
p200=Population.from_draws(cohort("validation",200),pc)
print("== T4 anuria>=6h %, day1 anuric hours %")
for lab,c in [("as built",cfg),("cap 20",cfg.with_(rate_max=20.)),("insensible 0",cfg.with_(insensible=0.)),("cap20+ins0",cfg.with_(rate_max=20.,insensible=0.)),("E all like run2-ish (V2 share .7, half~0)",cfg.with_(evap_v2_max=.7,evap_v2_half=.01))]:
    print(f"{lab:42s} {t4(c,p200)[0]:5.1f} {t4(c,p200)[1]:5.1f}")
p19=Population.from_draws(cohort("validation",200),pc.with_(k0_median=.19,theta=.88))
print("burnsim k0/theta, cap10 / cap20:",t4(cfg,p19)[0],t4(cfg.with_(rate_max=20.),p19)[0])
pop=Population.from_draws(cohort("validation",100),pc)
class Pure(Titrated):
    def next_rate(self,h,t,uo,rate,pop,cfg):
        s=.2; return rate*np.where(uo<cfg.uo_lo,1+s,np.where(uo>cfg.uo_hi,1-s,1.))
class PureFloor(Pure):
    def next_rate(self,h,t,uo,rate,pop,cfg):
        r=super().next_rate(h,t,uo,rate,pop,cfg)
        fl=(1500+20*(pop.weight-20))/24/pop.weight+pop.evap
        return np.maximum(r,fl) if t<24 else r
class Small(Pure):
    def next_rate(self,h,t,uo,rate,pop,cfg):
        return rate*np.where(uo<cfg.uo_lo,1.1,np.where(uo>cfg.uo_hi,.9,1.))
arms={"A2 schedule-step":Titrated(4.,ac,follow_schedule=True),"A2 pure titration (burnsim reading)":Pure(4.,ac),"A2 pure + burnsim floor":PureFloor(4.,ac),"pure +-10%":Small(4.,ac),"A3 schedule-step":Titrated(2.,ac,follow_schedule=True),"A3 pure":Pure(2.,ac)}
print("== validation n=100, comparator variants")
for k,(r,o) in run_arms(pop,arms,cfg).items(): print(f"{k:38s} TTR {o['ttr'].mean():5.1f} vol24 {o['vol24'].mean():.2f} olig {o['oliguric_h'].mean():.1f} over {o['over_h'].mean():.1f}")
ms=[PPO.load((Path(__file__).resolve().parents[2]/"runs"/"run3_combined"/"ppo")/f"seed{s}"/"final",device="cpu") for s in range(5)]
print("A4",np.mean([run_arms(pop,{"a":PPOArm(m,4.,ac)},cfg)["a"][1]["ttr"].mean() for m in ms]))
print("== noise-free A2:",run_arms(pop,{"a":Pure(4.,ac)},cfg,noise_sd=0.)["a"][1]["ttr"].mean())
sim=BatchSim(pop,cfg); 
for _ in range(48): sim.step(np.zeros(100))
print("== starved: V1<0 in %d/100, V2<0 in %d/100"%((sim.v1<0).sum(),(sim.v2<0).sum()))
