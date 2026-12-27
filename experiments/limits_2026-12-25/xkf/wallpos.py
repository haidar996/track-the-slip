"""Is every wall where the filter believes?  The wall is moved by hand (-40 to +40 mm); numbers of hop+bank, belief frozen at the bounce.  Error 0.5 s ahead, all forecasts and those in the last 0.5 s before the wall.
learned = wall as in the data | best for the whole set | from the OTHER hits at the same wall of the same match (possible in practice) | best for each hit (hindsight)."""
import sys, json; sys.dont_write_bytecode = True
from pathlib import Path
sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import hand as HA, learn as LE, numpy as np, real_data as RD
from real_data import build
from real_learn import interval
K, H, normal, sl, m = HA.K, HA.H, HA.normal, HA.sl, HA.m; side = {}
for folder in (RD.FOLDER, LE.SLIDE):
    for f in sorted((folder / "fits").glob("2026-*.npz")):
        F = np.load(f); c = {k: i for i, k in enumerate(F["keys"])}; M = F["M"]
        if len(M) == 0: continue
        U = M[M[:, c["useful"]] == 1]
        for e in np.unique(U[:, c["event"]]): v = U[U[:, c["event"]] == e]; seen = np.round(v[:, c["seen_before"]] + v[:, c["seen_after"]], 3); side[f.name[8:-4], int(e)] = int(v[np.lexsort((v[:, c["cam"]], -seen))[0], c["wall"]])
w = np.array([side[h["match"], h["event"]] for h in H]); D0 = build(H, (.5,), phase=(-.5, 0))[0]; D0["cam"] = HA.D["cam"]; S = [-.04, -.03, -.02, -.015, -.01, -.005, 0., .005, .01, .015, .02, .03, .04]; k0 = S.index(0.)
def err(D, x, d, **ch):
    e = np.full(len(H), np.nan); g = K.geometry(RD.L + d, None)
    for i, q in HA.FO.items(): e[q] = 1000 * K.launch_rms({**HA.N[x, i], **ch}, D, g, not x.startswith("roll"), ids=q)[:, 0]
    return e
for x, ch in (("hop+bank", dict(tb=100.)), ("roll+hop", {})):
    for name, D in (("all forecasts", HA.D), ("before the wall", D0)):
        M = np.array([err(D, x, d, **ch) for d in S]); ok = np.isfinite(M[k0])
        for t, g in (("90 normal", normal), ("19 sliding", sl)):
            q = np.flatnonzero(g & ok); al = M[:, normal & ok].mean(1).argmin(); own = []
            for i in q: o = np.flatnonzero((normal | sl) & ok & (m == m[i]) & (w == w[i]) & (np.arange(len(H)) != i)); own.append(M[M[:, o].mean(1).argmin(), i] if len(o) >= 3 else M[k0, i])
            own = np.array(own); d = own - M[k0, q]; lo, hi = interval(d, m[q]); print(f"{x:9s} {name:16s} {t:10s} as in the data {M[k0, q].mean():6.1f} | best for all ({1000 * S[al]:+.0f} mm) {M[al, q].mean():6.1f} | from other hits at the same wall {own.mean():6.1f} ({d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]) | best for each hit {M[:, q].min(0).mean():6.1f}", flush=True)
        if name == "all forecasts" and x == "hop+bank":
            b = 1000 * np.array(S)[M.argmin(0)]; print("   best place of the wall for each hit (mm), by match and wall:"); [print(f"      {a[:40]:40s} wall {s}: n {len(z):2d}  mean {z.mean():+5.1f}  std {z.std():4.1f}") for a, s in sorted(set(zip(m, w))) for z in [b[(m == a) & (w == s) & normal]] if len(z) >= 3]
