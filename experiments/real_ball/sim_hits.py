"""The same measurement on wall hits of our own DEVELOPMENT recordings (never the final ones): same fits as all_hits.py, 0.7 mm noise like the real cameras, no camera effect of hops because the true ground position is used.
In C and D the true spin is known, so the way to read the spin from positions can be tested, too.
Run with: python3 -W ignore -B sim_hits.py NAME FOLDER SECONDS"""
import sys, os; sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, glob, time
from all_hits import fit
name, folder, limit = sys.argv[1], sys.argv[2], float(sys.argv[3]); assert "final" not in folder; r, WALL, t0, out, n_files = 0.03, 1.22, time.time(), [], 0; F = sorted(glob.glob(folder + "/launch_*.npz")); rng = np.random.default_rng(0); F = [F[i] for i in rng.permutation(len(F))]
for f in F:
    if time.time() - t0 > limit: break
    z = np.load(f); n_files += 1; t, P, V = z["t_phys"], z["pos"][:, :2].astype(float), z["vel"][:, :2].astype(float); ft, X = z["frame_t"], z["true_xy"]; spin = z["spin"].astype(float) if "spin" in z.files else None; jump = np.r_[0, np.hypot(*np.diff(V, axis=0).T)]
    for ax in (0, 1):
        for sg in (1, -1):
            s, v = sg * P[:, ax], sg * V[:, ax]
            for i in np.flatnonzero((v[:-1] > 0.05) & (v[1:] <= 0.05) & (s[1:] > WALL - r - 0.015)):
                tc = t[i]; a, b, c, d = np.searchsorted(t, [tc - 0.25, tc - 0.012, tc + 0.012, tc + 0.5])
                if a < 1 or d >= len(t) or max(jump[a:b].max(), jump[c:d].max()) > 0.05: continue                                   # another hit too close in time
                vin = v[b]; roll = -np.polyfit(t[a:b], np.hypot(*V[a:b].T), 1)[0]
                if not 0.6 <= vin < 9 or roll > 1.6: continue                                                                        # useful = 0.6 m/s or faster, as for the real balls; it must roll before the hit
                m = (ft > tc + 0.004) & (ft <= tc + 0.5); T = ft[m] - tc; Q = 1000 * np.c_[WALL - r - sg * X[m, ax], X[m, 1 - ax]] + rng.normal(0, 0.7, (m.sum(), 2)); w = (lambda j: sg * (r * spin[j, 1] if ax == 0 else -r * spin[j, 0])) if spin is not None else (lambda j: np.nan); x = [vin, w(c) / vin, -v[c] / vin]
                for h in (True, False): e1, _ = fit(1, T, Q, 1000 * vin, None, max(1000 * roll, 10), h); e2, q = fit(2, T, Q, 1000 * vin, None, max(1000 * roll, 10), h); x += [e1, e2, q[2] / 1000 / vin, (q[2] - q[4] * q[6]) / 1000 / vin]
                out.append(x)
o = np.array(out); md = lambda x: "%5.2f [%5.2f, %5.2f]" % tuple(np.percentile(x[np.isfinite(x)], [50, 25, 75])) if np.isfinite(x).any() else "  -  "; print(f"{name}: {len(o)} hits in {n_files} launches ({time.time() - t0:.0f} s), speed {md(o[:, 0])} m/s; TRUE spin kept {md(o[:, 1])}, TRUE speed right after {md(o[:, 2])}")
for k, txt in ((3, "with hops   "), (7, "without hops")): print(f"    {txt}: error {md(o[:, k])} -> {md(o[:, k + 1])} mm, better in {(o[:, k + 1] < o[:, k]).sum()} of {len(o)}; right after {md(o[:, k + 2])}, rolling {md(o[:, k + 3])}, lost {md(1 - o[:, k + 3] / o[:, k + 2])}")
np.savez(os.path.join(os.path.dirname(folder), "real_ball", f"sim_{name}.npz"), o=o)
