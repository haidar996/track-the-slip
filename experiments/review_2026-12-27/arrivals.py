"""Checks of the real data (review of 2026-12-27): is a match file used twice, is the same hit counted in two parallel matches, and why were arrivals at a wall left out (first rule that fails)?  Only reads stored fits.  Run from ball_estimation/."""
import numpy as np, glob, json, os
J=json.load(open('outputs/real_ball_2025/result.json'))
def files(folder, keep=None): return [f for f in sorted(glob.glob(f'{folder}/fits/20*.npz')) if keep is None or os.path.basename(f)[:-4] in keep]
S={'2026 learning':files('outputs/real_ball'),'2026 test':files('outputs/real_ball_test'),'2025 learning':files('outputs/real_ball_2025',set(J['learning_matches'])),'2025 test':files('outputs/real_ball_2025',set(J['test_matches']))}
print({k:len(v) for k,v in S.items()}); names=[os.path.basename(f) for v in S.values() for f in v]; print('match files used twice:',len(names)-len(set(names)))
# absolute time and place of every arrival: the same hit in two files?
A=[]
for k,v in S.items():
    for f in v:
        z=np.load(f); M=z['M']; c={n:i for i,n in enumerate(z['keys'])}
        if not len(M): continue
        info=json.loads(str(np.load(f.replace('/fits/','/'))['info']))
        for m in M: A.append((info['t_start']+m[c['time']], m[c['along']], m[c['vn']] if np.isfinite(m[c['vn']]) else -1, os.path.basename(f)[:-4], k, m[c['event']], m[c['useful']]))
A.sort(key=lambda r:r[0]); t=np.array([a[0] for a in A]); n=0; same=0
for i in range(len(A)):
    j=i+1
    while j<len(A) and t[j]-t[i]<0.5:
        if A[i][3]!=A[j][3]:
            n+=1; close=abs(A[i][1]-A[j][1])<30 and abs(A[i][2]-A[j][2])<60; same+=close
            if close: print('   same hit?',A[i][3:],A[j][3:],round(t[j]-t[i],3))
        j+=1
print(len(A),'views; pairs of different files within 0.5 s:',n,', of these at the same place with the same speed:',same)
R=(('not at the wall (turns more than 10 cm away)',lambda D:np.abs(D['stop'])>=100),('at a goal',lambda D:D['goal']==1),('not seen well enough',lambda D:~((D['seen_before']>.8)&(D['seen_after']>.8))),('robot within 20 cm',lambda D:D['robot']<=200),('flying',lambda D:D['height']>=40),('slower than 0.6 m/s',lambda D:~(D['vn']>=600)),('not rolling freely before the wall',lambda D:~((D['a_before']>-1000)&(D['a_before']<400))))
for k,v in S.items():
    L=[]
    for q,f in enumerate(v):
        z=np.load(f); M=z['M']; K=list(z['keys'])
        if len(M): D={n:M[:,i] for i,n in enumerate(K)}; L.append({n:x[[max(np.flatnonzero(D['event']==e),key=lambda i:(D['useful'][i],D['clean'][i],D['seen_before'][i]+D['seen_after'][i])) for e in np.unique(D['event'])]] for n,x in D.items()})
    D={n:np.concatenate([x[n] for x in L]) for n in L[0]}; left=np.ones(len(D['stop']),bool); print(f"{k}: {len(left)} arrivals (with at least one view)")
    for name,r in R: b=left&r(D); left&=~b; print(f'    {b.sum():4d} {100*b.mean():5.1f} %  {name}')
    print(f'    {left.sum():4d} left; useful {int((D["useful"]==1).sum())}')
