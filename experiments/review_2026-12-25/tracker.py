"""The official ball tracker of a RoboCup team (TIGERs, saved in the logs) as the source of position and speed, with the same rolling law, walls and scored pictures as our rolling filter.  Exploratory.  Usage: tracker.py old|new"""
import sys, json, ctypes, inspect
import numpy as np
sys.path[:0] = ["experiments/real_ball", "experiments", "."]; import real_data as RD, slipkf as K, real_test as T, real_test_rehearsal as R
from real_learn import folds
src = inspect.getsource(RD.load_hits); a = "H.append(dict("; assert src.count(a) == 1; exec(src.replace(a, "H.append(dict(tr=(ax, sg, lh, wall, rb, side, th, T), "), RD.__dict__)
which = sys.argv[1]; folder = T.OLD if which == "old" else T.NEW; H = RD.load_hits(folder); HS = (0.2, 0.5, 1.0); D, when = RD.build(H, HS); L = RD.L; d = ctypes.c_double
if which == "old": E, P = R.old_errors([{k: v for k, v in h.items() if k != "tr"} for h in H]); F = {int(k): i for i, te in folds(H).items() if i != "all" for k in te}; num = lambda i: min((json.loads((R.OUT / f"roll+mu_fold{F[i]}_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_error"])["numbers"]
else: z = np.load(T.NEW / "result.npz"); E = {k[2:]: z[k] for k in z.files if k.startswith("E|")}; q = json.loads(T.LOCKED.read_text())["roll+mu"]["numbers"]; num = lambda i: q
e = np.full((len(H), 3), np.nan); gap = []; pos = []
for i, h in enumerate(H):
    ax, sg, lh, wall, rb, side, th, B = h["tr"]; o = D["ok"].reshape(-1, 3)[D["off"][i] // 6:][:D["nb"][i]]; g = D["tg"].reshape(-1, 3, 2)[D["off"][i] // 6:][:D["nb"][i]]; tt = B[:, 1] - th; t = _t = K._th(num(i)); sq = [[], [], []]
    for b in np.flatnonzero(o.any(1)):
        w = when[i][b]; k = np.flatnonzero(tt <= w + 1e-4)
        if not len(k) or w - tt[k[-1]] > 0.1: sq[0].append(np.nan); continue
        k = k[-1]; p, v = 1000 * B[k, 3:5], B[k, 6:8]; S = np.zeros(9); S[0] = L - (wall - rb - RD.OFFSET - sg * p[ax]) / 1000; S[1] = L * np.sign(lh) + (p[1 - ax] - np.sign(lh) * side) / 1000; S[2], S[3] = sg * v[ax], v[1 - ax]; S[7] = np.log(num(i)["a0"]); gap.append(w - tt[k]); now = 0.0
        n0 = np.argmin(np.abs(h["td"] - tt[k])); pos.append(np.hypot(*(S[:2] - h["xd"][n0])) if abs(h["td"][n0] - tt[k]) < 0.004 else np.nan)
        for j, s in enumerate(HS):
            m = (w - tt[k] if j == 0 else 0) + s - now; now = s; K._core.slipkf_move(K._p(S), d(m), max(1, int(np.ceil(m / 0.01 - 1e-9))), K._p(t), K._p(RD.GEO), 0)
            if o[b, j]: sq[j].append(((S[:2] - g[b, j]) ** 2).sum())
    e[i] = [1000 * np.sqrt(np.nanmean(x)) if len(x) and np.isfinite(x).any() else np.nan for x in sq]
m = np.array([h["match"] for h in H]); ok = np.isfinite(e[:, 1]); print(f"{len(H)} hits, tracker usable in {ok.sum()}; age of its state {1000 * np.median(gap):.1f} ms, distance to the camera position at the same time {1000 * np.nanmedian(pos):.1f} mm (median)")
for n, x in (("TIGERs tracker + rolling law", e), ("our rolling filter (roll+mu)", E["roll+mu"]), ("our slip filter (slip+mu)", E["slip+mu"])): print(f"   {n:32s}", "  ".join(f"{v:6.1f}" for v in np.nanmean(x[ok], 0)), "mm (0.2 / 0.5 / 1.0 s)")
for n in ("roll+mu", "slip+mu"): r = T.compare(E[n][:, 1], e[:, 1], m); print(f"   {n} against the tracker, 0.5 s: {r['difference']:+.1f} mm [{r['low']:+.1f}, {r['high']:+.1f}], better in {r['hits_better']} of {r['hits']} hits and {r['matches_better']} of {r['matches']} matches")
