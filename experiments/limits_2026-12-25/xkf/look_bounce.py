"""WARNING: this quick measurement is WRONG for hopping balls (the camera sees a ball in the air shifted towards the wall, and slow balls are already braked).  The fits with the hop (docs/real_ball_check_2026-12-25.md, section 7)
give 0.51 to 0.54 at every speed.  Kept because it is the reason why the formula `bend` exists in the code (switched off, never used for a result).

How does the bounce (speed after / before, normal to the wall) of the real balls depend on the speed?  Straight measurement (look_wall.py), old hits, only balls that nobody pushed or touched.
Formulas: constant; straight line (our filter: e = e0 - beta v, never below 0.05); power law e = c v^-p (plastic contact); line that levels off e = e1 + (e0 - e1) exp(-v/v0).
Score: mean absolute error of the speed after the wall (m/s), one match left out at a time."""
import sys, json, glob; sys.dont_write_bytecode = True
from pathlib import Path
sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn as LE, numpy as np
from scipy.optimize import least_squares
H, normal = LE.data("both"); T, C = np.load(LE.OUT / "turn.npz"), np.load(LE.OUT / "clean.npz"); v, w, m = T["vin"], -T["vout"], T["match"]; ok = np.isfinite(v) & np.isfinite(w) & (v > .2) & C["free"] & ~(C["kink_after"] > 15); e = w / v; a = C["a"]
print(f"{ok.sum()} hits ({(ok & normal).sum()} normal, {(ok & ~normal).sum()} left out)\nspeed (m/s)     n   bounce: median (middle half)      normal hits only     balls that still slide only")
for lo, hi in ((.2, .7), (.7, 1.2), (1.2, 1.7), (1.7, 2.3), (2.3, 3), (3, 4), (4, 6)):
    s = ok & (v >= lo) & (v < hi); f = lambda q: f"{np.median(e[q]):.2f} (n {q.sum():2d})" if q.any() else "-"
    if s.any(): print(f"{lo:4.1f} to {hi:3.1f}  {s.sum():4d}   {np.median(e[s]):.2f} ({np.percentile(e[s], 25):.2f} to {np.percentile(e[s], 75):.2f})   {f(s & normal):>24s}   {f(s & (a <= -1)):>24s}")
F = dict(constant=(lambda p, v: p[0] + 0 * v, [.6]), line=(lambda p, v: np.maximum(p[0] - p[1] * v, .05), [.8, .1]), power=(lambda p, v: p[0] * v ** -p[1], [.7, .25]), level=(lambda p, v: p[0] + p[1] * np.exp(-v / abs(p[2])), [.4, .5, 1.5]))
for name, s in (("all free hits", ok), ("90 normal", ok & normal), ("fast (> 3 m/s)", ok & (v > 3))):
    out = []
    for n, (f, p0) in F.items():
        r = np.full(len(v), np.nan)
        for u in set(m[s]):
            tr = ok & (m != u) if name != "90 normal" else ok & normal & (m != u); p = least_squares(lambda p: (f(p, v[tr]) - e[tr]) * v[tr], p0, loss="soft_l1", f_scale=.1).x; te = s & (m == u); r[te] = (f(p, v[te]) - e[te]) * v[te]
        q = least_squares(lambda p: (f(p, v[ok]) - e[ok]) * v[ok], p0, loss="soft_l1", f_scale=.1).x; out.append(f"{n} {np.nanmean(np.abs(r[s])):.3f} (mean {np.nanmean(r[s]):+.2f}; {' '.join(f'{x:.2f}' for x in q)})")
    print(f"{name:16s} n {s.sum():3d}   " + "   ".join(out))
fold = lambda pat: [min((json.loads(Path(x).read_text()) for x in glob.glob(str(LE.R / "outputs/real_ball/learned_v2" / f"{pat}_fold{i}_s?.json"))), key=lambda r: r["train_error"])["numbers"] for i in range(8)]
for f in ("slip+mu", "roll+mu"): n = fold(f); print(f"learned by {f}: e_wall {np.median([x['e_wall'] for x in n]):.2f}, beta {np.median([x['beta'] for x in n]):.3f}")
