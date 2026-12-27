"""Where does the ball really turn at every wall?  Straight measurement on the pictures: a curve of degree 2 through the last 0.15 s before the wall and one through the first 0.12 s after it; they cross at the wall (the hop starts at height 0 there, so the camera shift is 0 at the crossing).
Place of the wall for a hit = median of the OTHER hits at the same wall of the same match (at least 2), else as in the data.  Then the error of the filters with these places; nothing is learned."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import hand as HA, learn as LE, numpy as np, real_data as RD
from real_data import build
from real_learn import interval
K, H, normal, sl, m = HA.K, HA.H, HA.normal, HA.sl, HA.m
def sides():
    side = {}
    for folder in (RD.FOLDER, LE.SLIDE):
        for f in sorted((folder / "fits").glob("2026-*.npz")):
            F = np.load(f); c = {k: i for i, k in enumerate(F["keys"])}; M = F["M"]
            if len(M) == 0: continue
            U = M[M[:, c["useful"]] == 1]
            for e in np.unique(U[:, c["event"]]): v = U[U[:, c["event"]] == e]; seen = np.round(v[:, c["seen_before"]] + v[:, c["seen_after"]], 3); side[f.name[8:-4], int(e)] = int(v[np.lexsort((v[:, c["cam"]], -seen))[0], c["wall"]])
    return np.array([side[h["match"], h["event"]] for h in H])
def turn(h, before=.15, after=.12):
    """x of the crossing of the two curves (m, wall in the data = RD.L), nan if there are too few pictures."""
    t, x = h["td"], h["xd"][:, 0]; k = int(np.argmax(x)); T = t[k]; a = (t < T - .002) & (t > T - before); b = (t > T + .002) & (t < T + after)
    if a.sum() < 5 or b.sum() < 5: return np.nan
    p, q = np.polyfit(t[a] - T, x[a], 2), np.polyfit(t[b] - T, x[b], 2); r = np.roots(p - q); r = r[np.isreal(r)].real; r = r[np.abs(r) < .03]; return np.nan if not len(r) else np.polyval(p, r[np.abs(r).argmin()])
def place(X, w, i, need=2, own=False): o = [j for j in range(len(H)) if m[j] == m[i] and w[j] == w[i] and (own or j != i) and np.isfinite(X[j])]; return np.median(X[o]) if len(o) >= need else np.nan
if __name__ == "__main__":
    w = sides(); X = np.array([turn(h) for h in H]) - RD.L; print(f"turning point found for {np.isfinite(X).sum()} of {len(H)} hits; median {1000 * np.nanmedian(X):+.1f} mm, spread {1000 * np.nanstd(X):.1f} mm")
    for a, s in sorted(set(zip(m, w))): z = 1000 * X[(m == a) & (w == s)]; z = z[np.isfinite(z)]; len(z) >= 3 and print(f"   {a[:40]:40s} wall {s}: n {len(z):2d}  median {np.median(z):+6.1f} mm  spread (robust) {1.48 * np.median(np.abs(z - np.median(z))):4.1f}")
    P = np.array([place(X, w, i) for i in range(len(H))]); have = np.isfinite(P); P = np.where(have, P, np.nanmedian(X)); print(f"hits with at least 2 others at the same wall: {have.sum()} ({(have & normal).sum()} normal, {(have & sl).sum()} sliding)"); np.savez(LE.OUT / "wallplace.npz", place=P, turn=X, wall=w, have=have)
    # move the hit instead of the wall: all x of the hit are shifted by -P, the camera too
    def moved(sh, phase=None):
        G = [{**h, "xd": h["xd"] - [s, 0], "Z": h["Z"] - [s, 0]} for h, s in zip(H, sh)]; D = build(G, (.5,), **({} if phase is None else dict(phase=phase)))[0]; C = HA.D["cam"].copy(); C[:, 0] -= sh; D["cam"] = C; return D
    z = moved(0 * P); assert np.allclose(z["z"], HA.D["z"]) and np.allclose(z["tg"], HA.D["tg"]); print()
    for ph, name in ((None, "all forecasts"), ((-.5, 0), "last 0.5 s before the wall"), ((0, .2), "0 to 0.2 s after the wall")):
        D0, D1 = moved(0 * P, ph), moved(P, ph)
        for x, ch in (("hop+bank", dict(tb=100.)), ("roll+hop", {})):
            a, b = HA.err(x, D=D0, **ch), HA.err(x, D=D1, **ch); d = b - a; print(f"{name:28s}{x:10s}" + " | ".join(f"{t}: {np.nanmean(a[g]):6.1f} -> {np.nanmean(b[g]):6.1f} ({np.nanmean(d[g]):+5.1f} [{lo:+.1f}, {hi:+.1f}])" for t, g in (("normal", normal), ("fast", normal & (HA.v >= 1.5)), ("sliding", sl)) for q in [g & np.isfinite(d)] for lo, hi in [interval(d[q], m[q])]), flush=True)
