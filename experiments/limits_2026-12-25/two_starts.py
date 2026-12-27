"""Quick look, only OLD matches, nothing is learned: can the filter find out by itself whether the ball was kicked (starts without spin, slides) or already rolls?
Several copies of our filter run side by side. They differ only in the start. Each picture gives every copy points for how well it had expected the ball. The forecast comes from the best copy, or from the average weighted with the points.
Scoring as in all tests with real balls. Every match is forecast with constants that were learned without it. The common factor of the noise numbers comes from the other matches, too."""
import sys, json, glob, math, ctypes; sys.dont_write_bytecode = True
R0 = str(__import__('pathlib').Path(__file__).resolve().parents[2]); sys.path[:0] = [R0 + "/experiments/real_ball", R0 + "/experiments", R0]
import numpy as np
from pathlib import Path
from real_data import load_hits, build, L
import slipkf as K
from real_learn import interval, folds
tmp = Path(sys.argv[1]); a = np.load(tmp / "errors.npz")["a"]; G, X = load_hits(), load_hits(tmp); fold = {G[te[0]]["match"]: i for i, te in folds(G).items() if i != "all"}; HS = (0.2, 0.5, 1.0); p, d = K._p, ctypes.c_double
best = {i: min((json.loads(Path(x).read_text()) for x in glob.glob(f"{R0}/outputs/real_ball/learned_v2/slip+mu_fold{i}_s?.json")), key=lambda r: r["train_error"])["numbers"] for i in list(fold.values()) + ["all"]}
roll = {i: min((json.loads(Path(x).read_text()) for x in glob.glob(f"{R0}/outputs/real_ball/learned_v2/roll+mu_fold{i}_s?.json")), key=lambda r: r["train_error"])["numbers"] for i in list(fold.values()) + ["all"]}
START = {"learned": {}} | {f"{s:.2f}": dict(s_m=s, s0=.1) for s in (0., .25, .5, .75, 1.)}
def one(h):
    """-> forecasts of every copy, points (surprise and log det) of every copy up to each forecast, truth"""
    D = build([h], HS)[0]; o = D["ok"].reshape(-1, 3).astype(bool); g = D["tg"].reshape(-1, 3, 2); i = fold.get(h["match"], "all"); out = {}
    for n, s in START.items():
        th = best[i] | s; F = K.SlipKF(th, True, L=L, obs=None); R = th["sigma"] ** 2 * np.eye(2); q = ld = 0.0; cnt = 0; f = np.full(g.shape, np.nan); pts = np.zeros((len(g), 3))
        for k in range(6 * len(g)):
            if k < len(h["t"]):
                t, z = h["t"][k], h["Z"][k] if h["use"][k] else None
                if z is not None and F._on:
                    S, C = F._S.copy(), F._P.copy(); m = max(1, math.ceil((t - F.t) / .02 - 1e-9))
                    for _ in range(m): K._core.slipkf_frame(p(S), p(C), d((t - F.t) / m), p(np.zeros(2)), 0, p(F.th), p(F.geo), 1, 1)
                    V = C[:2, :2] + R; y = z - S[:2]; q += y @ np.linalg.solve(V, y); ld += math.log(np.linalg.det(V)); cnt += 1
                F.update(t, z, z is not None)
            if k % 6 == 0:
                pts[k // 6] = q, ld, cnt
                for j in np.flatnonzero(o[k // 6]): f[k // 6, j] = F.forecast(HS[j])[:2]
        out[n] = f, pts
    F = K.SlipKF(roll[i], False, L=L, obs=None); f = np.full(g.shape, np.nan)
    for k in range(6 * len(g)):
        if k < len(h["t"]): F.update(h["t"][k], h["Z"][k] if h["use"][k] else None, bool(h["use"][k]))
        if k % 6 == 0:
            for j in np.flatnonzero(o[k // 6]): f[k // 6, j] = F.forecast(HS[j])[:2]
    return out, f, o, g
rms = lambda f, o, g: np.array([1000 * math.sqrt(((f[o[:, j], j] - g[o[:, j], j]) ** 2).sum(-1).mean()) if o[:, j].any() else np.nan for j in range(3)])
A, B = [one(h) for h in G], [one(h) for h in X]; mg, mx = np.array([h["match"] for h in G]), np.array([h["match"] for h in X]); tot = np.array([[r[0]["learned"][1][-1, 0], r[0]["learned"][1][-1, 2]] for r in A])
c = {u: tot[mg != u].sum(0)[0] / tot[mg != u].sum(0)[1] / 2 for u in set(mg) | set(mx)}; print(f"common noise factor {np.median(list(c.values())):.2e}")
def join(r, names, c, how):
    f = np.stack([r[0][n][0] for n in names]); s = np.stack([-0.5 * r[0][n][1][:, 0] / c - 0.5 * r[0][n][1][:, 1] for n in names]); w = np.exp(s - s.max(0)); w = (s == s.max(0)) * 1.0 if how == "best" else w; w /= w.sum(0); return np.einsum("nk,nkjx->kjx", w, np.nan_to_num(f)) + 0 * f[0]
sl = a <= -1; print(f"error 0.5 s ahead (mm)                              normal hits ({len(G)})                         balls that slide before the wall ({sl.sum()})")
r0, r1 = (np.array([rms(r[1], r[2], r[3]) for r in Q])[:, 1] for Q in (A, B)); print(f"   {'rolling filter':44s} {np.nanmean(r0):6.1f} {'':34s} {np.nanmean(r1[sl]):6.1f}")
base = [np.array([rms(r[0]["learned"][0], r[2], r[3]) for r in Q])[:, 1] for Q in (A, B)]
def show(t, e0, e1):
    x = []
    for e, r, m in ((e0, r0, mg), (e1[sl], r1[sl], mx[sl])): u = e - r; lo, hi = interval(u, m); x.append(f"{np.nanmean(e):6.1f}  ({u.mean():+5.1f} [{lo:+5.1f}, {hi:+5.1f}])")
    print(f"   {t:44s} {x[0]}          {x[1]}")
for n in START: show(f"one start: {n}", *(np.array([rms(r[0][n][0], r[2], r[3]) for r in Q])[:, 1] for Q in (A, B)))
for t, names in (("2 starts: learned, no spin", ("learned", "1.00")), ("3 starts: learned, half, no spin", ("learned", "0.50", "1.00")), ("5 starts from rolling to no spin", tuple(START)[1:])):
    for how in ("best", "average"): show(f"{t} ({how})", *(np.array([rms(join(r, names, c[u], how), r[2], r[3]) for r, u in zip(Q, m)])[:, 1] for Q, m in ((A, mg), (B, mx))))
w = lambda r, u: (lambda s: tuple(START)[1:][int(np.argmax(s))])(np.array([-0.5 * r[0][n][1][-1, 0] / c[u] - 0.5 * r[0][n][1][-1, 1] for n in tuple(START)[1:]])); from collections import Counter
print("start chosen at the end: normal hits", dict(sorted(Counter(w(r, u) for r, u in zip(A, mg)).items())), "  sliding balls", dict(sorted(Counter(w(r, u) for r, u, s in zip(B, mx, sl) if s).items())))
