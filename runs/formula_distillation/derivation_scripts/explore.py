import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
import numpy as np, pandas as pd
from burnrl.env import load_calibrated
from burnrl.cohort import draw_cohort, Population
from burnrl.config import MASTER_SEED, OUTPUTS, RLConfig
from burnrl.model import simulate
from burnrl.metrics import outcomes
from burnrl.arms import standard_arms
from burnrl.ppo_arm import PPOArm
from stable_baselines3 import PPO
cfg,pc,ac=load_calibrated()
rng=lambda k:np.random.default_rng(np.random.SeedSequence(MASTER_SEED,spawn_key=(k,)))
pop=Population.from_draws(draw_cohort(500,rng(6),pc,prefix='DER'),pc)
models=[PPO.load(OUTPUTS/'ppo'/f'seed{s}'/'final.zip',device='cpu') for s in range(5)]
def summ(rec,name):
    o=outcomes(rec,pop,cfg); 
    print(f"{name:14s}",' '.join(f"{k}={o[k].mean():.2f}" for k in ('ttr','vol24','vol48','oliguric_h','over_h','peak_v2','min_v1_pct','rate_changes')))
    return o
for n,a in standard_arms(ac).items(): summ(simulate(pop,a,cfg,rng=rng(60)),n)
rows=[]
for s,m in enumerate(models):
    for st in (4.,2.):
        arm=PPOArm(m,st,ac); rec=simulate(pop,arm,cfg,rng=rng(60)); o=summ(rec,f'PPO s{s} {st}')
        if True:
            act=np.array(arm.actions).T
            for h in range(47):
                uo=rec['uo_obs']; 
                rows.append(pd.DataFrame(dict(seed=s,start=st,pid=np.arange(500),h=h+1,tbsa=pop.tbsa,inh=pop.inh,uo=uo[:,h],prev=uo[:,max(h-1,0)],rate=rec['rate'][:,h],cum=rec['rate'][:,:h+1].sum(1)/pop.tbsa,act=act[:,h])))
        if s==0: print(' median rate by hour',np.round(np.median(rec['rate'],0)[[0,2,4,6,8,10,12,16,20,24,30,36,47]],2))
        if st==4.:
            v=rec['rate'][:,:23].sum(1); X=np.c_[np.ones(500),pop.tbsa]; print('  vol24 mL/kg fit a,b',np.linalg.lstsq(X,v,rcond=None)[0], 'R2',np.corrcoef(v,pop.tbsa)[0,1]**2)
d=pd.concat(rows); d.to_parquet('d.parquet') if False else d.to_pickle('d.pkl')
d['pct']=np.array([-20,-10,0,10,20])[d.act]
d['phase']=pd.cut(d.h,[0,8,16,24,48])
d['ub']=pd.cut(d.uo,[-1,.1,.3,.5,.6,.7,.8,.9,1.,1.25,1.5,9]); d['tr']=pd.cut(d.uo-d['prev'],[-9,-.1,.1,9],labels=['fall','flat','rise'])
print(d.pivot_table(index=['phase','ub'],columns='tr',values='pct',aggfunc='mean',observed=True).round(1).to_string())
print(d.groupby('phase',observed=True).act.value_counts(normalize=True).unstack().round(2))
