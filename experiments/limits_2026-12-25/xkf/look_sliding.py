"""The 24 old hits in which the ball still slides before the wall: how does it really move?  Straight measurements on the pictures, no filter.
Before the wall: speed at the first and last 0.1 s, braking (slope of the speed) in the first and the second half.  After the wall: braking in 0.05-0.25 s and 0.4-1.0 s.   The same for the 90 normal hits (median)."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn as LE, numpy as np
H, normal = LE.data("both"); a = np.r_[np.zeros(normal.sum()), np.load(LE.SLIDE / "errors.npz")["a"]]
def speeds(h, lo, hi, w=0.05):
    """Speed every 0.02 s from a straight line through +-w s, only inside (lo, hi)."""
    t, x = h["td"], h["xd"]; T = np.arange(max(lo, t[0]) + w, min(hi, t[-1]) - w + 1e-9, .02); out = []
    for q in T:
        m = np.abs(t - q) <= w; out.append(np.hypot(*np.polyfit(t[m], x[m], 1)[0]) if m.sum() > 4 else np.nan)
    return T, np.array(out)
def slope(T, v, lo, hi): m = (T >= lo) & (T <= hi) & np.isfinite(v); return np.polyfit(T[m], v[m], 1)[0] if m.sum() > 4 else np.nan
rows = []
for h in H:
    T, v = speeds(h, -1, -.005); n = len(T); mid = T[n // 2] if n else 0; U, w = speeds(h, .01, 1); rows.append([h["td"][0], v[0] if n else np.nan, v[-1] if n else np.nan, slope(T, v, -9, mid), slope(T, v, mid, 0), w[0] if len(w) else np.nan, slope(U, w, .05, .25), slope(U, w, .4, 1.0)])
X = np.array(rows); s = ~normal & (a <= -1); names = "begin (s)|speed first|speed at wall|braking 1st half|braking 2nd half|speed after|braking 0.05-0.25|braking 0.4-1.0".split("|")
print(" " * 34 + "  ".join(f"{n:>17s}" for n in names))
for i in np.flatnonzero(s): print(f"{H[i]['match'][11:42]:32s}  " + "  ".join(f"{x:17.2f}" for x in X[i]))
for t, m in (("24 sliding, median", s), ("90 normal, median", normal)): print(f"{t:32s}  " + "  ".join(f"{x:17.2f}" for x in np.nanmedian(X[m], 0)))
