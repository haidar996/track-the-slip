"""The turning points are right; the bounce (speed after / before) printed at the end is NOT, see look_bounce.py.

Where do the real balls turn back?  The filter believes: at x = +L for every hit (one offset of 12 mm for all matches).  Straight measurement, no filter:
line + constant braking through the last 0.12 s before and the first 0.12 s after the turn; the two curves cross at the turning point.  Printed: turning point minus L (mm; + = behind the believed wall)."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn as LE, numpy as np
from real_data import L
H, normal = LE.data("both"); m = np.array([h["match"] for h in H]); C = np.load(LE.OUT / "clean.npz")
def turn(h, w=.12):
    t, x = h["td"], h["xd"][:, 0]; k = int(np.argmax(x)); out = []
    for side in (1, -1):                                    # the pictures next to the turn are left out: they can show the contact itself
        q = (t >= t[k] - w) & (t <= t[k] - .008) if side == 1 else (t >= t[k] + .008) & (t <= t[k] + w)
        if q.sum() < 5: return np.nan, np.nan, np.nan
        out.append(np.polyfit(t[q] - t[k], x[q], 2 if q.sum() > 7 else 1))
    r = np.roots(np.polysub(*out)); r = r[np.isreal(r)].real; r = r[np.abs(r) < .03]
    if not len(r): return np.nan, np.nan, np.nan
    s = r[np.argmin(np.abs(r))]; return 1000 * (np.polyval(out[0], s) - L), np.polyval(np.polyder(out[0]), s), np.polyval(np.polyder(out[1]), s)
if __name__ == "__main__":
    T = np.array([turn(h) for h in H]); np.savez(LE.OUT / "turn.npz", place=T[:, 0], vin=T[:, 1], vout=T[:, 2], match=m); q = np.isfinite(T[:, 0]); print(f"{q.sum()} of {len(H)} hits measured; turning point minus believed wall: median {np.median(T[q, 0]):+.1f} mm, middle half {np.percentile(T[q, 0], 25):+.1f} to {np.percentile(T[q, 0], 75):+.1f}, 90 % between {np.percentile(T[q, 0], 5):+.1f} and {np.percentile(T[q, 0], 95):+.1f}")
    for u in sorted(set(m)):
        for n, g in (("normal", normal), ("left out", ~normal)):
            s = (m == u) & q & g
            if s.any(): print(f"   {u[:44]:44s} {n:9s} n {s.sum():3d}  median {np.median(T[s, 0]):+7.1f}   " + " ".join(f"{x:+.0f}" for x in np.sort(T[s, 0])))
    s = q & normal & C["free"]; e = -T[s, 2] / T[s, 1]; v = T[s, 1]; print(f"\nbounce (speed after / before, normal to the wall), normal hits: median {np.median(e):.2f}, middle half {np.percentile(e, 25):.2f} to {np.percentile(e, 75):.2f}; correlation with the speed {np.corrcoef(v, e)[0, 1]:+.2f}, with the turning point {np.corrcoef(T[s, 0], e)[0, 1]:+.2f}")
    print("inside one match (middle half - median):", {u[:12]: f"{np.median(e[m[s] == u]):.2f} ({np.percentile(e[m[s] == u], 25):.2f}-{np.percentile(e[m[s] == u], 75):.2f}, n {int((m[s] == u).sum())})" for u in sorted(set(m[s])) if (m[s] == u).sum() > 3})
