"""Can the law of the filter describe the path of the sliding balls at all?  For every hit one fit of the whole path (no filter, no forecast): position and speed at the start, share of rolling at the start,
floor friction mu_s, rolling resistance a0, bounce e, wall friction mu_w.  Many starting values (share of rolling -0.5, 0, 0.5, 1 with two frictions), because the first version with two starts got stuck (2026-12-25, 19:28).
Printed: RMS distance between the fitted path and the pictures before / after the hit (mm), and the fitted numbers; and the RMS forecast error of the filter 'none' in the groups of look_errors.py."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import look_errors as LO, numpy as np, ctypes
from scipy.optimize import least_squares
K, H, normal, a, m = LO.K, LO.H, LO.normal, LO.a, LO.m; GEO = LO.GEO; I = {n: i for i, n in enumerate(K.NAMES)}
def path(p, t, hop, grip):
    th = np.zeros(len(K.NAMES)); th[I["mu_s"]], th[I["e_wall"]], th[I["mu_w"]] = p[5], p[7], p[8]; th[I["hop"]], th[I["grip"]] = (p[9], 0) if hop else (0, p[9] if grip else 0); S = np.zeros(K.NX); S[:4] = p[:4]; S[4], S[5] = -p[4] * p[3], p[4] * p[2]; S[7] = np.log(max(p[6], .05)); X = np.zeros((len(t), 2)); X[0] = S[:2]
    for i in range(1, len(t)): d = t[i] - t[i - 1]; n = max(1, int(np.ceil(d / .005 - 1e-9))); K._core.slipkf_move(K._p(S), ctypes.c_double(d), n, K._p(th), K._p(GEO), 1); X[i] = S[:2]
    return X
def fit(h, hop=False, grip=False):
    t, x = h["td"], h["xd"]; q = t < t[0] + .08; v = np.array([np.polyfit(t[q], x[q, i], 1)[0] for i in (0, 1)]); best = None; n = 10 if hop or grip else 9
    lo, hi = np.r_[x[0] - .1, v - 2, -.5, .03, .05, .2, .01, 0][:n], np.r_[x[0] + .1, v + 2, 1.5, 1.5, 3, .99, 1.5, 3 if hop else 1][:n]
    F = lambda p: ((path(p, t, hop, grip) - x) * 1000).ravel(); start = [np.clip(np.r_[x[0], v, r0, mu, .35, e, .3, .3][:n], lo + 1e-6, hi - 1e-6) for r0 in (-.5, 0., .5, 1.) for mu in (.2, .3) for e in (.5, .75)]; c = [np.minimum(np.abs(F(p)), 200).sum() for p in start]
    for i in np.argsort(c)[:4]:
        r = least_squares(F, start[i], bounds=(lo, hi), x_scale=np.r_[.01, .01, .1, .1, .3, .05, .1, .05, .1, .3][:n], loss="soft_l1", f_scale=30., diff_step=1e-4, max_nfev=25); r = least_squares(F, np.clip(r.x, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), x_scale=np.r_[.01, .01, .1, .1, .3, .05, .1, .05, .1, .3][:n], loss="soft_l1", f_scale=3., diff_step=1e-4, max_nfev=25)
        if best is None or r.cost < best.cost: best = r
    d = np.linalg.norm((path(best.x, t, hop, grip) - x) * 1000, axis=1); return best.x, np.sqrt((d[t < 0] ** 2).mean()) if (t < 0).any() else np.nan, np.sqrt((d[t >= 0] ** 2).mean()) if (t >= 0).any() else np.nan
if __name__ == "__main__":
    from multiprocessing import Pool
    s = np.flatnonzero(~normal & (a <= -1)); n90 = np.flatnonzero(normal)[::9]; jobs = [H[i] for i in np.r_[s, n90]]; C = np.load(LO.LE.OUT / 'clean.npz')
    with Pool(2) as P: A = P.map(fit, jobs, chunksize=2)
    print(f"{'':26s}  begin  speed | path fits (mm) before / after | rolls  mu_s   a0     e   mu_w | forecast error of the filter 'none' (mm) in the 5 groups")
    for i, (p, u, w) in zip(np.r_[s, n90], A):
        h = H[i]; sp = np.hypot(*p[2:4])
        if i in s: th = LO.best(LO.R / f"outputs/real_ball/learned_v2/slip+mu_fold{LO.match.get(m[i], 'all')}_s?.json"); Q = LO.run(h, th); g = "  ".join(f"{1000 * np.sqrt((Q[Q[:, 0] == k, 1:3] ** 2).sum(1).mean()):5.0f}" if (Q[:, 0] == k).any() else "    -" for k in range(5))
        else: g = ""
        print(f"{h['match'][11:37]:26s} {h['td'][0]:6.2f} {sp:6.2f} | {u:8.1f} {w:8.1f}              | {p[4]:5.2f} {p[5]:5.2f} {p[6]:5.2f} {p[7]:5.2f} {p[8]:5.2f} | {g}" + ("" if C["free"][i] else "   PUSHED before the wall") + ("   touched after the wall" if C["kink_after"][i] > 15 else ""))
