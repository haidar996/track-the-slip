"""Is the path of the ball BEFORE the wall smooth?  No filter, no forecast, no law: straight measurements on the pictures before the hit only.
A ball that nobody touches slows down smoothly, so x(t) and y(t) are smooth curves: polynomials of degree 3 (one change from sliding to rolling is still followed within some mm).
kink = RMS distance to the best such curve (mm); gain = largest increase of the speed inside the piece (m/s; a free ball never gets faster).
Rule (fixed before any filter was compared on the groups): the path is free if kink <= 5 mm and gain <= 0.15 m/s.   Saved: outputs/limits/xkf/clean.npz"""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn as LE, numpy as np
H, normal = LE.data("both"); a = np.r_[np.zeros(normal.sum()), np.load(LE.SLIDE / "errors.npz")["a"]]; s = ~normal & (a <= -1); f = ~normal & (a >= .4)
def piece(h, lo, hi, deg=3):
    t, x = h["td"], h["xd"]; q = (t >= lo) & (t <= hi)
    if q.sum() < 8: return np.nan, np.nan
    t, x = t[q], x[q]; r = np.stack([x[:, i] - np.polyval(np.polyfit(t, x[:, i], deg), t) for i in (0, 1)], 1); w = .04; T = np.arange(t[0] + w, t[-1] - w, .02); v = []
    for u in T: m = np.abs(t - u) <= w; v.append(np.hypot(*np.polyfit(t[m], x[m], 1)[0]) if m.sum() > 3 else np.nan)
    v = np.array(v); g = np.nanmax(v - np.fmin.accumulate(v)) if len(v) and np.isfinite(v).any() else np.nan; return 1000 * np.sqrt((r ** 2).sum(1).mean()), g
if __name__ == "__main__":
    B = np.array([piece(h, -9, -.004) for h in H]); A = np.array([piece(h, .03, 9) for h in H]); free = (B[:, 0] <= 5) & ~(B[:, 1] > .15); np.savez(LE.OUT / "clean.npz", kink=B[:, 0], gain=B[:, 1], kink_after=A[:, 0], gain_after=A[:, 1], free=free, normal=normal, a=a)
    for n, g in (("90 normal", normal), ("24 still slide", s), ("6 get faster", f)): print(f"{n:16s} free path before the wall: {(free & g).sum():3d} of {g.sum():3d};  kink before: median {np.nanmedian(B[g, 0]):5.1f}, 75 % {np.nanpercentile(B[g, 0], 75):5.1f}, largest {np.nanmax(B[g, 0]):6.1f} mm;  after: median {np.nanmedian(A[g, 0]):5.1f}, largest {np.nanmax(A[g, 0]):6.1f} mm;  too short for the test: {np.isnan(B[g, 0]).sum()}")
    print("\nthe 24 that still slide:   kink before / gain / kink after"); [print(f"   {H[i]['match'][11:42]:32s} {B[i, 0]:7.1f} {B[i, 1]:6.2f} {A[i, 0]:7.1f}   {'free' if free[i] else ''}") for i in np.flatnonzero(s)]
