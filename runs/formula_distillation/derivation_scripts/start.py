from rules2 import *
for st in (2.,2.5,3.,3.5,4.):
    print(st,{k:round(v,2) for k,v in ev(Proj(st,3,.1,.2)).items()})
def lin(a,b):  # rate chosen so half of (a+b*TBSA) goes in by hour 8, as the formulas do
    return lambda p,c:(a+b*p.tbsa)/2/7
for a,b in((60,1.7),(60,1.2),(40,1.7)): print('lin',a,b,{k:round(v,2) for k,v in ev(Proj(4.,3,.1,.2,vf=lin(a,b))).items()})
c20=cfg.with_(rate_max=20.)
for n,a in(('A2',Level(4.,.2)),('A3',Level(2.,.2)),('rule4',Proj(4.,3,.1,.2)),('rule2',Proj(2.,3,.1,.2)),('lin',Proj(4.,3,.1,.2,vf=lin(60,1.7)))): print('cap20',n,{k:round(v,2) for k,v in ev(a,c=c20).items()})
# PPO volume need, mean over seeds
import pandas as pd
d=pd.read_pickle('d.pkl'); x=d[(d.start==4)&(d.h==23)].groupby('pid').agg(cum=('cum','mean'),tbsa=('tbsa','first'),inh=('inh','first')); x['v']=x.cum*x.tbsa
for n,X in(('a+b*TBSA',np.c_[np.ones(len(x)),x.tbsa]),('+inh',np.c_[np.ones(len(x)),x.tbsa,x.inh]),('b*TBSA',np.c_[x.tbsa])):
    b,*_=np.linalg.lstsq(X,x.v,rcond=None); e=x.v-X@b; print(n,np.round(b,2),'MAE',round(abs(e).mean(),1),'RMSE',round((e**2).mean()**.5,1))
print('per %TBSA by TBSA third', x.groupby(pd.cut(x.tbsa,[20,40,60,70])).cum.mean().round(2).to_dict())
d['pct']=np.array([-20,-10,0,10,20])[d.act]; d['dd']=d.uo-d.prev
q=d[(d.start==4)&(d.uo.between(.3,.5))]; print('UO .3-.5: share cut/hold/raise when rising>=.1, flat, falling', [(n,len(g),(g.pct<0).mean().round(2),(g.pct==0).mean().round(2),(g.pct>0).mean().round(2)) for n,g in q.groupby(pd.cut(q.dd,[-9,-.0999,.0999,9]))])
q=d[(d.start==4)&(d.uo.between(.5,1))]; print('in band', [(n,len(g),(g.pct<0).mean().round(2),(g.pct==0).mean().round(2),(g.pct>0).mean().round(2)) for n,g in q.groupby(pd.cut(q.dd,[-9,-.0999,.0999,9]))])
q=d[(d.start==4)&(d.h>8)]; print('after h8: raise share',(q.pct>0).mean(),'cut',(q.pct<0).mean())
