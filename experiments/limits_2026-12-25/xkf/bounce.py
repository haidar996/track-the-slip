"""Can the bounce itself be forecast better?  Forecasts 0.5 s ahead, made in the last 0.5 s before the wall (so the bounce lies between now and the target).  Numbers of hop+bank (learned on the other matches), belief frozen at the bounce.
For every hit the restitution is varied by hand: e = learned + d.  Then:  learned | best d of the whole set (hindsight) | best d from the OTHER hits of the same match (possible in practice: earlier hits in the same hall) | best d for this single hit (hindsight, a limit that no filter reaches).
The same for the wall friction and the hop."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import hand as HA, numpy as np
from real_data import build
from real_learn import interval
H, normal, sl, m = HA.H, HA.normal, HA.sl, HA.m; D = build(H, (.5,), phase=(-.5, 0))[0]; D["cam"] = HA.D["cam"]; ids = np.flatnonzero(normal | sl)
def study(name, grid, x="hop+bank", fz=dict(tb=100.)):
    M = np.array([HA.err(x, D=D, **fz, **{name: (lambda z, d=d: d(z))}) for d in grid[1]]); lab = grid[0]; k0 = lab.index(grid[2]); base = M[k0]; ok = np.isfinite(base)
    out = {}
    for t, g in (("90 normal", normal), ("19 sliding", sl)):
        q = np.flatnonzero(g & ok); allbest = M[:, normal & ok].mean(1).argmin(); own = np.array([M[M[:, [j for j in ids if ok[j] and m[j] == m[i] and j != i]].mean(1).argmin(), i] if sum((m == m[i]) & ok) > 5 else base[i] for i in q]); d = own - base[q]; lo, hi = interval(d, m[q])
        print(f"{x:9s} {name:7s} {t:10s} learned {base[q].mean():6.1f} | best for all ({lab[allbest]}) {M[allbest, q].mean():6.1f} | from the other hits of the same match {own.mean():6.1f}  ({d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]) | best for each hit {M[:, q].min(0).mean():6.1f}")
    return M, lab
add = [-.2, -.15, -.1, -.075, -.05, -.025, 0., .025, .05, .075, .1, .15, .2]; G = ([f"{d:+.3f}" for d in add], [lambda z, d=d: min(.98, z + d) for d in add], "+0.000")
M, lab = study("e_wall", G); study("e_wall", G, "roll+hop", {}); mul = [.25, .5, .75, 1., 1.25, 1.5, 2.]; study("hop", ([f"x{d}" for d in mul], [lambda z, d=d: z * d for d in mul], "x1.0")); study("mu_w", ([f"x{d}" for d in mul], [lambda z, d=d: z * d for d in mul], "x1.0")); study("mu_s", ([f"x{d}" for d in mul], [lambda z, d=d: z * d for d in mul], "x1.0"))
b = np.array(add)[M.argmin(0)]; q = np.flatnonzero(normal & np.isfinite(M[6])); v = np.array([abs(h["speed"]) for h in H]); print(f"\nbest change of the restitution for each normal hit: mean {b[q].mean():+.3f}, spread (std) {b[q].std():.3f};  share of the spread that lies between the matches {np.var([b[q][m[q] == x].mean() for x in m[q]]) / b[q].var():.2f}")
for x in sorted(set(m[q])): z = b[q][m[q] == x]; print(f"   {x[:42]:42s} n {len(z):2d}  mean {z.mean():+.3f}  std {z.std():.3f}")
print("correlation of the best change with the speed towards the wall: %.2f" % np.corrcoef(b[q], v[q])[0, 1])
