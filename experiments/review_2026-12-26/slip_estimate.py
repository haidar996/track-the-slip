"""Analysis, no test: slip that the slip filter estimates around the 90 learning hits of 2026 (constants of the locked test).  Run from ball_estimation/: python3 -W ignore -B experiments/review_2026-12-26/slip_estimate.py  ->  logs/review_slip_estimate.log"""
import sys,json,numpy as np; sys.dont_write_bytecode=True
sys.path[:0]=["experiments/real_ball","experiments","."]
import step_11f_residual as S, slipkf as K, real_data as RD, real_test as T
def one(num,t,z,v,kw,hit):
    kf=K.SlipKF(num,True,**kw); kf.reset(); o=[]
    for a,b,c in zip(t,z,v):
        kf.update(float(a),b,bool(c))
        if kf._on: s,P=kf._S,kf._P; J=np.zeros((2,P.shape[0])); J[0,2]=1;J[0,5]=-1;J[1,3]=1;J[1,4]=1; q=np.trace(J@P@J.T); o.append((a-hit,np.hypot(s[2]-s[5],s[3]+s[4]),np.sqrt(max(q,0)),np.hypot(s[2],s[3]),np.sqrt(max(np.trace(P[2:4,2:4]),0))))
    return np.array(o)
def table(name,A):
    print(name)
    for a,b in ((-.5,-.3),(-.3,-.15),(-.15,-.03),(.03,.1),(.1,.2),(.2,.35),(.35,.6)):
        m=[x[(x[:,0]>=a)&(x[:,0]<b)&(x[:,3]>.1)] for x in A]; m=np.concatenate(m); print(f"  {a:+.2f}..{b:+.2f} s: n {len(m):4d}  slip/speed {np.median(m[:,1]/m[:,3]):.2f}  slip {np.median(m[:,1]):.2f} m/s  std of slip/speed {np.median(m[:,2]/m[:,3]):.2f}  std slip/std velocity {np.nanmedian(m[:,2]/m[:,4]):.2f}")
RD.OFFSET=12.0; H=RD.load_hits(T.OLD); Q=json.load(open("experiments/real_ball/locked_numbers.json"))["slip+mu"]["numbers"]; print("keys",list(H[0]),H[0]["t"][[0,-1]])
kw=dict(L=RD.L,obs=None); table("real, learning hits 2026",[one(Q,h["t"],h["Z"],h["use"],kw,h.get("t_hit",0.0)) for h in H])
