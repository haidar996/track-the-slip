"""Review 7: the closest idea as a rival.  The software of the RoboCup team TIGERs Mannheim (class FlatKickSolverNonLin3Factor) fits, after a contact with a ROBOT, a path (slide, then roll) to the new positions; the ball starts with a SHARE of the
spin with which it rolled before the contact, and the share is fitted, too.  The software ignores walls.  Here the same idea is used at walls, in its favour:
  - the time of the hit is known (from the complete recording; a robot would have to find it);  - start place and BOTH components of the start velocity are fitted (the software takes the direction from the first five pictures);
  - its constants (sliding and rolling deceleration, share of the inertia, spin share) are learned on the same hits as the constants of our filters, for the same goal (error 0.5 s ahead).
Versions (the one with the smallest LEARNING error counts, chosen before any test hit is used):
  free      share between 0 and 0.86 fitted for every forecast (0.86 = upper limit in the software)
  smooth    as in the software: the fitted share goes through a moving average (0.95 old + 0.05 new per picture) that starts at a learned constant
  fixed     share = learned constant
  prior     share fitted, but pulled to a learned constant with a learned strength (not in the software; the best that this idea can do)
Scored: the forecasts 0.5 s ahead of our tests that are made after the hit, when at least 5 pictures show the new motion (a path fit cannot forecast earlier).  All methods at the same times.  Also: "rolling filter until then, path fit afterwards" over all times.
The pilot of the night (log logs/review7_path_fit_pilot.log) used this file as it was in commit 65b0102.  Now: learning of the constants for the comparison, ONLY on the learning hits of 2026 (90) and 2025 (40), over the forecasts without a second wall
(function second_wall), two starts for every version, the smaller learning error counts.
Run from ball_estimation/:  OMP_NUM_THREADS=1 nice python3 -W ignore -B experiments/review_7_2026-12-29/path_fit.py constants 2026|2025"""
import sys, json; sys.dont_write_bytecode = True; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
from pathlib import Path
R = Path(__file__).resolve().parents[2]; "slipkf" in sys.modules or sys.path.insert(0, str(R / "experiments/review_2026-12-27/constant_slip")); import slipkf as K; assert "constant_slip" in K.__file__ or "review_7" in K.__file__          # wall_place.py brings its own copy of the core
sys.path[:0] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import numpy as np, real_data as RD, real_test as T
from scipy.optimize import minimize
read = lambda p: json.loads(Path(p).read_text()); Y5 = R / "outputs/real_ball_2025"; best = lambda f, k: {a: b for a, b in min((read(f.format(j)) for j in range(3)), key=lambda r: r[k])["numbers"].items() if a in K.SPEC}; FMAX, NMIN = 0.86, 5


class names:
    def __init__(s, keep): s.keep = keep
    def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(s.keep) if (Path(p).parent / f"{k}.npz").exists()]


def event(year, matches):
    """Hits of one event and the published constants of our filters.  matches: 'learn' (learning hits) or 'test' (the known test hits; only compare.py uses them)."""
    J = read(Y5 / "result.json")
    if year == "2026": RD.OFFSET, RD.glob, FOLDER = 12.0, __import__("glob"), R / "outputs/real_ball" if matches == "learn" else T.NEW; q = read(T.LOCKED); TH = {"rolling": q["roll+mu"]["numbers"], "slip": q["slip+mu"]["numbers"]}
    else: RD.OFFSET, RD.glob, FOLDER = J["offset_mm"], names(J["learning_matches" if matches == "learn" else "test_matches"]), Y5; TH = {"rolling": best(str(Y5 / "learned/roll_s{}.json"), "train_mm"), "slip": best(str(Y5 / "learned/none_s{}.json"), "train_mm")}
    TH["constant"] = best(str(R / f"outputs/review_constant_slip/constant_{year}_s{{}}.json"), "train_mm"); return RD.load_hits(FOLDER), TH


def err(th, D, kind): K._core.slipkf_mode(1 if kind == "constant" else 0); return 1000 * K.launch_rms(th, D, RD.GEO, kind != "rolling", threads=1)[:, 0]


class Fits:
    """All path fits of all scored forecasts at once: arrays (forecast, picture)."""
    def __init__(s, H, D, when):
        s.hit, s.at = np.repeat(np.arange(len(H)), D["nb"]), np.concatenate(when); ok = D["ok"].reshape(-1).astype(bool); tg = D["tg"].reshape(-1, 2); s.n = np.array([((H[i]["td"] > 0) & (H[i]["td"] <= a + 1e-9)).sum() for i, a in zip(s.hit, s.at)]); s.use = ok & (s.at > 0) & (s.n >= NMIN); f = s.f = np.flatnonzero(s.use); s.tg, s.now = tg[f], s.at[f]; m = s.n[f].max()
        s.t, s.x, s.w, s.vin = np.zeros((len(f), m)), np.zeros((len(f), m, 2)), np.zeros((len(f), m)), np.zeros((len(f), 2))
        for k, j in enumerate(f):
            h = H[s.hit[j]]; q = (h["td"] > 0) & (h["td"] <= s.at[j] + 1e-9); c = q.sum(); s.t[k, :c], s.x[k, :c], s.w[k, :c] = h["td"][q], h["xd"][q], 1; b = (h["td"] < 0) & (h["td"] >= -0.15); b = b if b.sum() >= 4 else (h["td"] < 0); s.vin[k] = np.polyfit(h["td"][b], h["xd"][b], 1)[0] if b.sum() >= 3 else 0          # no pictures before the hit: no spin, as in the software

    def path(s, P, share, c, t):
        """P: start place, start velocity.  c: sliding deceleration, rolling deceleration, share of the slip that the speed loses until the ball rolls (2/7 for a solid ball)."""
        a_s, a_r, g = c; v = P[:, 2:]; u = v - share[:, None] * s.vin; U = np.hypot(*u.T) + 1e-9; Ts = g * U / a_s; e = u / U[:, None]; vs = v - g * u; V = np.hypot(*vs.T) + 1e-9; Tr = V / a_r; r = vs / V[:, None]
        a, b = np.minimum(t, Ts[:, None]), np.clip(t - Ts[:, None], 0, Tr[:, None]); return P[:, None, :2] + v[:, None] * a[..., None] - e[:, None] * (a_s / 2 * a ** 2)[..., None] + vs[:, None] * b[..., None] - r[:, None] * (a_r / 2 * b ** 2)[..., None]

    def solve(s, c, share, free=False, pull=0.0, f0=0.0, its=9):
        """Damped Gauss-Newton, all fits side by side.  free: the share is a fifth unknown between 0 and FMAX; pull: strength (m per unit of the share) of the pull to f0.  -> path parameters, share"""
        N = len(s.f); W = s.w[..., None]; t1 = np.where(s.w > 0, s.t, 0); n = s.w.sum(1); mt = t1.sum(1) / n; mx = (s.x * W).sum(1) / n[:, None]; vel = (((t1 - mt[:, None]) * s.w)[..., None] * (s.x - mx[:, None])).sum(1) / (((t1 - mt[:, None]) ** 2) * s.w).sum(1)[:, None]; P = np.c_[mx - vel * mt[:, None], vel]; q = np.full(N, share, float); d = 4 + free; lam = np.full(N, 1e-3)
        def res(P, q): r = ((s.path(P, q, c, s.t) - s.x) * W).reshape(N, -1); return np.c_[r, pull * (q - f0)] if free else r
        r0 = res(P, q); e0 = (r0 ** 2).sum(1)
        for _ in range(its):
            J = np.empty((N, r0.shape[1], d))
            for k in range(4): Q = P.copy(); Q[:, k] += 1e-5; J[..., k] = (res(Q, q) - r0) / 1e-5
            if free: J[..., 4] = (res(P, q + 1e-4) - r0) / 1e-4
            A = np.einsum("nij,nik->njk", J, J); g = np.einsum("nij,ni->nj", J, r0); A += (lam[:, None] * np.einsum("njj->nj", A) + 1e-12)[..., None] * np.eye(d); step = -np.linalg.solve(A, g[..., None])[..., 0]; P2 = P + step[:, :4]; q2 = np.clip(q + step[:, 4], 0, FMAX) if free else q; r1 = res(P2, q2); e1 = (r1 ** 2).sum(1); y = e1 < e0; P[y], e0[y], r0[y] = P2[y], e1[y], r1[y]; q = np.where(y, q2, q); lam = np.where(y, lam / 5, lam * 8)
        return P, q

    def error(s, c, P, q, H): z = s.path(P, q, c, (s.now + 0.5)[:, None])[:, 0]; d = ((z - s.tg) ** 2).sum(1); i = s.hit[s.f]; k = np.bincount(i, minlength=H); s.single = 1000 * np.sqrt(d); return 1000 * np.sqrt(np.bincount(i, d, H) / np.where(k, k, np.nan)), k


def run(F, kind, th, H):
    c = (np.exp(th[0]), np.exp(th[1]), 1 / (1 + np.exp(-th[2]))); f0 = FMAX / (1 + np.exp(-th[3])) if len(th) > 3 else 0.5
    if kind == "fixed": P, q = F.solve(c, f0)
    elif kind == "free": P, q = F.solve(c, 0.43, free=True, pull=1e-4, f0=0.43)
    elif kind == "prior": P, q = F.solve(c, f0, free=True, pull=np.exp(th[4]), f0=f0)
    elif kind == "smooth": P, q = F.solve(c, 0.43, free=True, pull=1e-4, f0=0.43); a = 0.95 ** (F.n[F.f] - NMIN + 1); P, q = F.solve(c, a * f0 + (1 - a) * q)          # the share of the last fit stands for all earlier ones: in favour of the rival
    return (c, f0, *F.error(c, P, q, H))


START = {"fixed": [np.log(2.5), np.log(.3), np.log(2 / 5), 0.0], "free": [np.log(2.5), np.log(.3), np.log(2 / 5)], "smooth": [np.log(2.5), np.log(.3), np.log(2 / 5), 0.0], "prior": [np.log(2.5), np.log(.3), np.log(2 / 5), 0.0, np.log(0.01)]}


def second_wall(H, F):
    """True for the forecasts for which the ball stays more than 10 cm away from the side walls from the hit until the target.  The path fit knows no second wall, so only these forecasts are used, for all methods."""
    g = np.zeros(len(F.f), bool)
    for k, j in enumerate(F.f): h = H[F.hit[j]]; q = (h["td"] > 0) & (h["td"] <= F.at[j] + 0.5 + 1e-9); g[k] = np.abs(h["xd"][q, 1]).max() < RD.L - 0.1
    return g


def rms(F, sel, H): """Error of every hit over the chosen forecasts (after run).""" ; i = F.hit[F.f]; k = np.bincount(i, sel, H); return np.sqrt(np.bincount(i, F.single ** 2 * sel, H) / np.where(k, k, np.nan))


SECOND = {"fixed": [np.log(1.5), np.log(.25), np.log(.28), .9], "free": [np.log(1.5), np.log(.25), np.log(.28)], "smooth": [np.log(1.5), np.log(.25), np.log(.28), .9], "prior": [np.log(1.5), np.log(.25), np.log(.28), .9, np.log(.05)]}


def learn(F, kind, H, good, x0):
    x0 = np.array(x0); goal = lambda th: (run(F, kind, th, H), np.nanmean(rms(F, good, H)))[1]
    z = minimize(goal, x0, method="Nelder-Mead", options=dict(maxfev=120 if len(x0) < 5 else 150, xatol=.01, fatol=.02, initial_simplex=np.vstack([x0, x0 + .4 * np.eye(len(x0))]))); return z.fun, z.x


if __name__ == "__main__" and ARG[:1] == ["constants"]:
    import time
    year = ARG[1]; t0 = time.time(); H, TH = event(year, "learn"); D, when = RD.build(H, (0.5,)); F = Fits(H, D, when); good = second_wall(H, F); out = {}; mk = F.use.copy(); mk[F.f] = good; b = D | dict(ok=np.ascontiguousarray(mk, np.uint8).reshape(D["ok"].shape), count=np.bincount(F.hit, mk, len(H)).astype(int)[:, None])
    print(f"LEARNING HITS {year}: {len(H)} hits; {len(good)} forecasts at least {NMIN} pictures after the hit, {good.sum()} of them without a second wall, in {len(set(F.hit[F.f][good]))} hits.  Our filters there (published constants, inside their learning data): " + ", ".join(f"{k} {np.nanmean(err(TH[k], b, k)):.1f}" for k in TH) + " mm", flush=True)
    for kind in START:
        a = [learn(F, kind, len(H), good, x) for x in (START[kind], SECOND[kind])]; e, th = min(a, key=lambda r: r[0]); c, f0 = run(F, kind, th, len(H))[:2]; out[kind] = dict(learning_error=float(e), both_starts=[float(x[0]) for x in a], th=[float(x) for x in th], sliding=float(c[0]), rolling=float(c[1]), loss=float(c[2]), share=float(f0) if len(th) > 3 else None)
        print(f"   {kind:6s} learning error {e:5.1f} mm (starts {a[0][0]:.1f} / {a[1][0]:.1f}); sliding {c[0]:.2f}, rolling {c[1]:.2f} m/s2, loss of slip {c[2]:.2f}" + (f", share {f0:.2f}" if len(th) > 3 else "") + (f", pull {1000 * np.exp(th[4]):.0f} mm" if len(th) > 4 else "") + f"   {time.time() - t0:.0f} s", flush=True); (R / f"outputs/review_7/path_fit_constants_{year}.json").write_text(json.dumps(out, indent=1))
