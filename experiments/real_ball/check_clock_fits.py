"""Does the result 'the ball slides first, then it rolls' (summary.py) hold with the corrected picture times?  The same fits and rules as in all_hits.py, but every track gets the regular clock of the camera (real_data.clock).
Corrected copies of the saved hits go into a temporary folder.  Run: python3 -I -B check_clock_fits.py <folder with the hits> <temporary folder>"""
import sys, glob, os; sys.path.insert(0, "/home/haidar/.local/lib/python3.10/site-packages"); sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, all_hits as h
from wall_hits import tracks
from scipy.stats import wilcoxon


def clock(k, t):                                                                                  # the same function as in real_data.py (that file needs the filter program, this check does not)
    s = np.ones(len(k), bool)
    for _ in range(6): p = np.polyfit(k[s], t[s], 1); r = np.abs(t - np.polyval(p, k)); s = r <= max(0.0015, np.median(r))
    return np.polyval(p, k)


src, tmp = sys.argv[1:3]; os.makedirs(tmp, exist_ok=True); a, b, extra = [], [], 0; c = {k: i for i, k in enumerate(h.KEYS)}
for f in sorted(glob.glob(src + "/2026-*.npz")):
    w = np.load(f); B = w["balls"].copy(); old = np.load(src + "/fits/" + os.path.basename(f))["M"]
    if len(old) == 0: continue
    for e in np.unique(B[:, 0]):
        for cam in np.unique(B[B[:, 0] == e, 2]):
            i = np.flatnonzero((B[:, 0] == e) & (B[:, 2] == cam)); q = B[i][:, 1:]
            for r in tracks(q):
                k = q[r, 6] - q[r[0], 6]; t0 = q[r[0], 0]
                if len(r) > 20 and (np.diff(k) > 0).all() and 0.012 < (q[r[-1], 0] - t0) / k[-1] < 0.016: B[i[r], 1] = t0 + clock(k, q[r, 0] - t0)
    E = w["events"].copy()                                                                        # the hits are found again by their exact time, so the list of hits gets the corrected times, too
    for x in E: i = np.flatnonzero((B[:, 0] == x[0]) & (B[:, 2] == x[3])); j = i[np.abs(w["balls"][i, 1] - x[1]).argmin()]; assert abs(w["balls"][j, 1] - x[1]) < 1e-6; x[1] = B[j, 1]
    g = os.path.join(tmp, os.path.basename(f)); np.savez(g, **{k: (B if k == "balls" else E if k == "events" else w[k]) for k in w.files}); new = h.views(g, 0)[0]; o = {(x[c["event"]], x[c["cam"]]): x for x in new}
    for x in old[old[:, c["useful"]] == 1]: y = o.get((x[c["event"]], x[c["cam"]])); a.append(x); b.append(y if y is not None else np.full(len(x), np.nan))
    extra += int((new[:, c["useful"]] == 1).sum())
a, b = np.array(a), np.array(b); ok = np.isfinite(b[:, c["e2"]]); q = lambda x: np.round(np.nanpercentile(x, [25, 50, 75]), 3); print(f"{len(a)} views, {ok.sum()} fitted again; views that the rules call useful now: {extra}"); a, b = a[ok], b[ok]
for k, t in (("e1", "error rolls at once [mm]"), ("e2", "error slides, then rolls [mm]"), ("out", "right after"), ("roll", "rolling again")): print(f"   {t:32s} log times {q(a[:, c[k]])}  ->  regular clock {q(b[:, c[k]])}")
for n, x in (("log times", a), ("regular clock", b)): d = x[:, c["e2"]] - x[:, c["e1"]]; print(f"   {n}: slides-then-rolls better in {(d < 0).sum()} of {len(d)}, p = {wilcoxon(d, alternative='less').pvalue:.1e}; lost before it rolls again {np.median(1 - x[:, c['roll']] / x[:, c['out']]):.3f}")
