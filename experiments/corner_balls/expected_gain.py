"""Planning only, no real ball: how large should the difference (constant slip - spin memory) be for real corner balls?
Truth = our law with the numbers learned on the real floor, but restitution (sd 0.07), floor friction (15 %) and wall friction (30 %) change from bounce to bounce, camera noise 1 mm, 70 pictures per second.
Usage: python3 -B expected_gain.py 2025|2026 N"""
import sys, json, ctypes; sys.dont_write_bytecode=True
from pathlib import Path
R=Path(__file__).resolve().parents[2]; y,N=sys.argv[1],int(sys.argv[2]); sys.path.insert(0,str(R/'experiments/review_2026-12-27/constant_slip'))
import numpy as np, slipkf as K
assert 'constant_slip' in K.__file__
read=lambda p: json.loads(Path(p).read_text()); c=ctypes.c_double; geo=K.geometry(6.0,None); g=np.random.default_rng(int(y))
con=min((read(R/f'outputs/review_constant_slip/constant_{y}_s{j}.json') for j in range(3)),key=lambda r:r['train_mm'])['numbers']
sys.path[:0]=[str(R/'experiments/real_ball')]
our=read(R/'experiments/real_ball/locked_numbers.json')['slip+mu']['numbers'] if y=='2026' else {k:v for k,v in min((read(R/f'outputs/real_ball_2025/learned/none_s{j}.json') for j in range(3)),key=lambda r:r['train_mm'])['numbers'].items() if k in K.SPEC}
def move(s,dt,th): K._core.slipkf_mode(0); K._core.slipkf_move(K._p(s),c(dt),max(1,int(round(dt/0.001))),K._p(K._th(th)),K._p(geo),1)
def ball(v1,v2,gap):
    """rolls to the wall x = 6 (speed v1 towards it), would reach y = 6 after `gap` s; returns times (0 = first contact) and places"""
    th=dict(our); th['mu_s']*=np.exp(.15*g.standard_normal()); th['mu_w']*=np.exp(.3*g.standard_normal()); th['e_wall']=float(np.clip(th['e_wall']+.07*g.standard_normal(),.35,.9)); th['beta']=our.get('beta',0)
    a=th['a0']*(1+th['k']*np.hypot(v1,v2)); back=0.8; f=1+a*back/np.hypot(v1,v2); u=np.array([v1,v2])*f; x0=np.array([6.0,6.0-v2*gap])-0.5*(u+np.array([v1,v2]))*back
    s=np.array([x0[0],x0[1],u[0],u[1],-u[1],u[0],0.,np.log(th['a0']),0.]); dt=1/70; T,X,V=[0.],[s[:2].copy()],[s[2:4].copy()]
    for k in range(int((back+gap+0.75)/dt)): move(s,dt,th); T.append((k+1)*dt); X.append(s[:2].copy()); V.append(s[2:4].copy())
    T,X,V=np.array(T),np.array(X),np.array(V); hit=lambda i: T[np.flatnonzero(np.diff(np.sign(V[:,i]))<0)[0]+1] if (np.diff(np.sign(V[:,i]))<0).any() else np.nan
    return T,X,hit(0),hit(1)
def run(mode,th,T,Z,when,h):
    K._core.slipkf_mode(mode); e=K.SlipKF(th,True,L=6.0,obs=None); out={}
    for i,t in enumerate(T):
        e.update(t,Z[i])
        if i in when and e.ready: out[i]=[e.forecast(x)[:2] for x in h]
    return out
HS=(0.2,0.5); rows=[]
for n in range(N):
    v1=g.uniform(.6,3.2); v2=g.uniform(.6,3.2); gap=g.uniform(0.02,.4); T,X,t1,t2=ball(v1,v2,gap)
    if not np.isfinite(t1+t2): continue
    Z=X+.001*g.standard_normal(X.shape); when=[i for i in range(len(T)) if t1<=T[i]<=t2+.2 and i%3==0]; A=run(0,our,T,Z,set(when),HS); B=run(1,con,T,Z,set(when),HS); r=[]
    for j,h in enumerate(HS):
        ea,eb=[],[]
        for i in when:
            q=T[i]+h
            if q<t2 or q>T[-1] or i not in A: continue
            p=np.array([np.interp(q,T,X[:,0]),np.interp(q,T,X[:,1])]); ea.append(np.sum((np.array(A[i][j])-p)**2)); eb.append(np.sum((np.array(B[i][j])-p)**2))
        r+= [1000*np.sqrt(np.mean(ea)),1000*np.sqrt(np.mean(eb))] if ea else [np.nan]*2
    slip=(1.88*.65 if y=='2025' else 1.43*.6)*v1; Ts=2*slip/(7*our['mu_s']*9.81); rows.append((v1,v2,t2-t1,Ts,*r))
Q=np.array(rows); left=1-Q[:,2]/Q[:,3]                                                                                    # share of the slide that is left at the second wall
print(f'{y}: {len(Q)} synthetic corner balls, sliding time after the first wall, median {np.median(Q[:,3]):.2f} s')
for name,m in (('rolls again before wall 2',left<=0),('slides at wall 2, up to half left',(left>0)&(left<=.5)),('slides at wall 2, more than half left',left>.5),('slides at wall 2, all',left>0)):
    o=[]
    for j,h in enumerate(HS):
        a,b=Q[m,4+2*j],Q[m,5+2*j]; d=(a-b)[np.isfinite(a-b)]; k=((1.645+.842)*d.std()/abs(d.mean()))**2 if len(d)>3 else np.nan; o.append(f'{h} s: ours {np.nanmean(a):5.1f}, constant {np.nanmean(b):5.1f}, difference {d.mean():+6.1f} (sd {d.std():4.1f}), balls needed {k:5.0f}')
    print(f'   {name:38s} n={m.sum():4d} | '+' | '.join(o))
