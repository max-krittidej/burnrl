from rules import *
class Proj:
    """P = UO + g*(UO - UO_prev); P<lo: +up; lo..mid: hold; mid..hi: -small ; P>hi: -dn"""
    def __init__(s,start,g,up=.2,dn=.2,lo=.5,hi=1.,mid=None,small=0,vf=None): s.__dict__.update(locals()); s.st=start
    def initial_rate(s,p,c): s.prev=None; return s.vf(p,c) if s.vf else formula_rate(c.t_start,s.st,p,c,ac)
    def next_rate(s,h,t,uo,r,p,c):
        pr=uo if s.prev is None else s.prev; P=uo+s.g*(uo-pr); s.prev=uo.copy()
        f=np.where(P<s.lo,1+s.up,np.where(P>s.hi,1-s.dn,1.))
        if s.mid: f=np.where((P>=s.mid)&(P<=s.hi),1-s.small,f)
        return r*f
if __name__=='__main__':
    print('std thresholds .5/1, +-step')
    for g in(0,.5,1,1.5,2,3,4,5):
        print(g,[(st,round(ev(Proj(4.,g,st,st))['ttr'],1),round(ev(Proj(2.,g,st,st))['ttr'],1)) for st in(.1,.15,.2)])
    res=[]
    for g in(1,2,3,4):
      for up in(.05,.1,.2):
        for dn in(.1,.15,.2):
          for lo in(.2,.3,.4,.5):
            for hi in(.8,1.,1.2):
              for mid,sm in((None,0),(.7,.05),(.7,.1),(.8,.05)):
                if mid and mid>=hi: continue
                a=ev(Proj(4.,g,up,dn,lo,hi,mid,sm)); res.append((a['ttr'],a['vol24'],a['min_v1_pct'],g,up,dn,lo,hi,mid,sm))
    res.sort(key=lambda x:-x[0])
    for r in res[:15]: print([round(float(x),2) if x is not None else None for x in r])
    print('simple only (mid None):')
    for r in [r for r in res if r[8] is None][:10]: print([round(float(x),2) if x is not None else None for x in r])
    print('simple, integer g, std thresholds'); 
    for r in [r for r in res if r[8] is None and r[6]==.5 and r[7]==1.][:6]: print([round(float(x),2) if x is not None else None for x in r])
    print({k:round(v,2) for k,v in ev(Proj(4.,*res[0][3:])).items()}, {k:round(v,2) for k,v in ev(Proj(2.,*res[0][3:])).items()})
