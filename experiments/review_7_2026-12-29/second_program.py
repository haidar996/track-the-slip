"""Second program for compare.py: are its errors right?  Nothing is learned or chosen here; the frozen constants (constants.json) and the published ones are used, and the errors per hit are compared with outputs/review_7/compare_test.npz.
  fit     path fit written anew from the rules (docs/path_fit_and_wall_place_design.md): one forecast after the other with scipy.optimize.least_squares (compare.py: own Gauss-Newton for all forecasts at once)
  filter  slip filter from the reproduction that was written from the text of the paper alone (experiments/review_paper_2026-12-27/from_the_paper.py); the variance of the place of the wall is added here by hand
Own statistics: bootstrap over whole matches with another random number generator, Wilcoxon test.
Run from ball_estimation/:  python3 -W ignore -B experiments/review_7_2026-12-29/second_program.py"""
import os; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import sys, json, glob, time; sys.dont_write_bytecode = True; sys.argv = sys.argv[:1]
from pathlib import Path
from multiprocessing import Pool
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/review_paper_2026-12-27"), str(R / "experiments/real_ball"), str(R)]
import numpy as np, from_the_paper as F
from scipy.optimize import least_squares
from scipy.stats import wilcoxon
RD, T, C = F.RD, F.T, json.loads((Path(__file__).parent / "constants.json").read_text()); Y5 = R / "outputs/real_ball_2025"; J = json.loads((Y5 / "result.json").read_text())


def recordings(y):
    if y == "2026": RD.OFFSET, RD.glob = 12.0, glob; return RD.load_hits(T.NEW)
    RD.OFFSET, RD.glob = J["offset_mm"], F.names(J["test_matches"]); return RD.load_hits(Y5)


def scored(h):
    """Times of the forecasts of one hit and the true places 0.5 s later (section 5 of the paper): every 6th picture, at least 0.1 s after the first one, moving ball, target measured."""
    q, out = np.flatnonzero(h["use"]), []
    for k in range(0, len(h["t"]), 6):
        if k < q[1]: continue
        t = h["t"][k]; m = np.abs(h["td"] - t) <= 0.05
        if t - h["t"][q[0]] < 0.1 - 1e-9 or m.sum() < 3 or np.hypot(*np.polyfit(h["td"][m], h["xd"][m], 1)[0]) < 0.05: continue
        p, good = RD.target(h, np.array([t + 0.5]))
        if good[0]: out.append((k, t, p[0]))
    return out


def served(h, t):
    """Can the path fit forecast at time t?  At least 5 pictures after the hit; until the target the ball stays more than 10 cm away from the side walls."""
    a = (h["td"] > 0) & (h["td"] <= t + 1e-9); b = (h["td"] > 0) & (h["td"] <= t + 0.5 + 1e-9); return t > 0 and a.sum() >= 5 and np.abs(h["xd"][b, 1]).max() < F.L - 0.1


def place(p, t, vin, c):
    """Place at the times t.  p: start place, start velocity, share of the old rolling spin.  First constant deceleration against the slip until the slip is gone, then constant deceleration against the velocity until the ball rests."""
    slide, roll, loss = c; v0 = p[2:4]; slip = v0 - p[4] * vin; size = np.hypot(*slip) + 1e-12; end = loss * size / slide; d = slip / size; v1 = v0 - loss * slip; speed = np.hypot(*v1) + 1e-12; t = np.asarray(t, float)[:, None]
    a, b = np.minimum(t, end), np.clip(t - end, 0, speed / roll); return p[:2] + v0 * a - d * slide * a ** 2 / 2 + v1 * b - v1 / speed * roll * b ** 2 / 2


def fit(y):
    H = recordings(y); th = C["path_fit"][y]["prior"]["th"]; c = (np.exp(th[0]), np.exp(th[1]), 1 / (1 + np.exp(-th[2]))); f0 = 0.86 / (1 + np.exp(-th[3])); pull = np.exp(th[4]); e, n = np.full(len(H), np.nan), 0
    for i, h in enumerate(H):
        d2 = []
        for k, t, goal in scored(h):
            if not served(h, t): continue
            b = (h["td"] < 0) & (h["td"] >= -0.15); b = b if b.sum() >= 4 else h["td"] < 0; vin = np.polyfit(h["td"][b], h["xd"][b], 1)[0] if b.sum() >= 3 else np.zeros(2)
            m = (h["td"] > 0) & (h["td"] <= t + 1e-9); T_, X = h["td"][m], h["xd"][m]; line = np.polyfit(T_, X, 1); p0 = np.r_[line[1], line[0], f0]
            z = least_squares(lambda p: np.r_[(place(p, T_, vin, c) - X).ravel(), pull * (p[4] - f0)], p0, bounds=(np.r_[[-np.inf] * 4, 0], np.r_[[np.inf] * 4, 0.86]), x_scale=[.01, .01, .1, .1, .1], xtol=1e-11, ftol=1e-11, gtol=1e-13); d2.append(((place(z.x, [t + 0.5], vin, c)[0] - goal) ** 2).sum())
        if d2: e[i] = 1000 * np.sqrt(np.mean(d2)); n += len(d2)
    return ("path fit", y), e, None, n


def filt(a):
    """The filter of the reproduction over all scored times; errors per hit over all forecasts and over those that the path fit can serve."""
    name, y = a; H = recordings(y); base = json.loads(Path(T.LOCKED).read_text())["slip+mu"]["numbers"] if y == "2026" else min((json.loads((Y5 / f"learned/none_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_mm"])["numbers"]
    th = dict(beta=0.0) | (C["filters"][f"{y}|slip+place"]["numbers"] if name == "slip+place" else base); sp = th.get("sig_p", 0.0); todo = [{k: g for k, t, g in scored(h)} for h in H]; e = [[] for _ in H]
    N = max(len(h["t"]) for h in H); n = len(H); on = np.zeros(n, bool); s, P = np.zeros((n, 9)), np.zeros((n, 9, 9)); q = [np.flatnonzero(h["use"]) for h in H]
    for k in range(N):
        live = np.array([k < len(h["t"]) for h in H]); go = np.flatnonzero(on & live)
        if len(go):
            dt = np.array([H[i]["t"][k] - H[i]["t"][k - 1] for i in go]); free = F.exact(s[go], dt, th, walls=False)[0]; s[go], P[go] = F.step(s[go], P[go], dt, th)
            for ax in (0, 1): out = (np.abs(free[:, ax]) > F.L) & (free[:, ax] * free[:, 2 + ax] > 0); P[go, ax, ax] += out * ((1 + th["e_wall"]) * sp) ** 2          # the wall may be somewhere else: this moves the ball by (1 + e) times the error, only along the normal
            z = np.array([H[i]["Z"][k] for i in go]); seen = np.array([H[i]["use"][k] for i in go]); old = np.array([H[i]["Z"][q[i][q[i] < k][-1]] for i in go]); seen &= ~(z == old).all(1); j = go[seen]; s[j], P[j] = F.update(s[j], P[j], z[seen], th)
        b = np.array([i for i in range(n) if q[i][1] == k])
        if len(b): z1, z2 = (np.array([H[i]["Z"][q[i][m]] for i in b]) for m in (0, 1)); s[b], P[b] = F.start(z1, z2, np.array([H[i]["t"][q[i][1]] - H[i]["t"][q[i][0]] for i in b]), th); on[b] = True
        I = [i for i in range(n) if on[i] and k in todo[i]]
        if I:
            f = s[I].copy()
            for _ in range(50): f = F.move(f, np.full(len(I), 0.01), th)[0]
            for i, g in zip(I, f): e[i].append((H[i]["t"][k], ((g[:2] - todo[i][k]) ** 2).sum()))
    root = lambda v: 1000 * np.sqrt(np.mean(v)) if len(v) else np.nan; return (name, y), np.array([root([d for t, d in x if served(H[i], t)]) for i, x in enumerate(e)]), np.array([root([d for t, d in x]) for x in e]), sum(served(H[i], t) for i, x in enumerate(e) for t, d in x)


def job(a): return fit(a[1]) if a[0] == "path fit" else filt(a)


def stats(d, m):
    ok = np.isfinite(d); d, m = d[ok], m[ok]; u = np.unique(m); S, K = np.array([d[m == x].sum() for x in u]), np.array([(m == x).sum() for x in u]); w = np.random.Generator(np.random.PCG64DXSM(20261229)).multinomial(len(u), np.full(len(u), 1 / len(u)), 20000); b = (w @ S) / (w @ K); return d.mean(), *np.percentile(b, [2.5, 97.5]), (d < 0).sum(), len(d), wilcoxon(d).pvalue


if __name__ == "__main__":
    t0 = time.time(); Z = np.load(R / "outputs/review_7/compare_test.npz", allow_pickle=True); E = {}
    with Pool(4) as p:
        for key, after, every, n in p.imap_unordered(job, [(k, y) for k in ("slip", "slip+place", "path fit") for y in ("2026", "2025")]):
            E[key] = (after, every); name, y = key
            for what, mine, old in (("after", after, Z[f"{y}|after|{name}"]), ("all", every, Z[f"{y}|all|{name}"][:, 1] if every is not None else None)):
                if mine is not None: d = np.abs(mine - old); print(f"{y} {name:10s} {what:5s}: second program {np.nanmean(mine):6.2f} mm, compare.py {np.nanmean(old):6.2f} mm; difference per hit: median {np.nanmedian(d):.4f}, largest {np.nanmax(d):.2f} mm; same hits: {(np.isnan(mine) == np.isnan(old)).all()}" + (f"; {n} forecasts after the hit" if what == "after" else "") + f"   ({time.time() - t0:.0f} s)", flush=True)
    for y in ("2026", "2025"):
        m = Z[f"{y}|match"]
        for text, a, b in (("path fit - slip, after the hit", E["path fit", y][0], E["slip", y][0]), ("path fit - slip+place, after the hit", E["path fit", y][0], E["slip+place", y][0]), ("slip+place - slip, all forecasts", E["slip+place", y][1], E["slip", y][1])):
            r = stats(a - b, m); print(f"{y} {text:38s} {r[0]:+6.2f} [{r[1]:+.2f}, {r[2]:+.2f}], better in {r[3]} of {r[4]}, two-sided p = {r[5]:.1e}")
