import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
import numpy as np, itertools
from burnrl.env import load_calibrated
from burnrl.cohort import draw_cohort, Population
from burnrl.config import MASTER_SEED
from burnrl.model import simulate
from burnrl.metrics import outcomes
from burnrl.arms import formula_rate
cfg,pc,ac=load_calibrated()
rng=lambda k:np.random.default_rng(np.random.SeedSequence(MASTER_SEED,spawn_key=(k,)))
pop=Population.from_draws(draw_cohort(500,rng(6),pc,prefix='DER'),pc)
class Level:
    def __init__(s,start,step,lo=.5,hi=1.): s.st,s.s,s.lo,s.hi=start,step,lo,hi
    def initial_rate(s,p,c): return formula_rate(c.t_start,s.st,p,c,ac)
    def next_rate(s,h,t,uo,r,p,c): return r*np.where(uo<s.lo,1+s.s,np.where(uo>s.hi,1-s.s,1.))
class Trend:
    """rise -> cut; flat & upper band -> small cut; high -> cut; low & not rising -> raise"""
    def __init__(s,start,d=.1,up=.1,big=.2,small=.1,loc=.3,mid=.75,hi=1.0,lowhold=.3,init=None):
        s.__dict__.update(locals()); s.st=start
    def initial_rate(s,p,c): s.prev=None; return formula_rate(c.t_start,s.st,p,c,ac)
    def next_rate(s,h,t,uo,r,p,c):
        pr=uo if s.prev is None else s.prev; d=uo-pr; s.prev=uo.copy()
        rise=d>=s.d; fall=d<=-s.d
        f=np.ones_like(r)
        f=np.where(rise&(uo>=s.loc),1-s.big,f)
        f=np.where(~rise&~fall&(uo>s.mid),1-s.small,f)
        f=np.where((uo>s.hi)&~fall,1-s.big,f)
        f=np.where((uo>1.5),1-s.big,f)
        f=np.where((uo<s.lowhold)&~rise,1+s.up,f)
        return r*f
def ev(a,p=pop,c=cfg,k=60,**kw):
    o=outcomes(simulate(p,a,c,rng=rng(k),**kw),p,c); return {x:o[x].mean() for x in('ttr','vol24','vol48','oliguric_h','over_h','peak_v2','min_v1_pct','rate_changes')}
if __name__=='__main__':
    P=lambda n,e:print(f"{n:34s}",' '.join(f"{k}={v:.2f}" for k,v in e.items()))
    for s in(4.,2.):
        for st in(.05,.1,.15,.2): P(f'level {s} {st}',ev(Level(s,st)))
    best=max(((ev(Level(4.,st,lo,hi))['ttr'],st,lo,hi) for st in(.05,.08,.1,.12,.15,.2) for lo in(.2,.3,.4,.5) for hi in(.6,.7,.8,.9,1.)))
    print('best tuned level-only Parkland',best); P('  ',ev(Level(4.,*best[1:])))
    res=[]
    for d,up,big,small,loc,mid,hi,lh in itertools.product((.1,.2),(.1,.2),(.15,.2),(.05,.1),(.2,.3,.5),(.6,.75,.9),(1.,),(.2,.3,.4,.5)):
        a=Trend(4.,d,up,big,small,loc,mid,hi,lh); e=ev(a); b=ev(Trend(2.,d,up,big,small,loc,mid,hi,lh)); res.append(((e['ttr']+b['ttr'])/2,e['ttr'],b['ttr'],e['vol24'],(d,up,big,small,loc,mid,hi,lh)))
    res.sort(reverse=True)
    for r in res[:12]: print(r)
    P('best trend P',ev(Trend(4.,*res[0][-1]))); P('best trend B',ev(Trend(2.,*res[0][-1])))
