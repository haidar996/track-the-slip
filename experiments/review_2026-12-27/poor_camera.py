"""Real balls seen by a worse camera.  An analysis after the tests (review of the whole work, 2026-12-27).

Weak point: the cameras of the league measure the ball with about 1 mm of noise.  A robot has a worse camera.  So far only the simulator answers what happens then.
Here the recorded positions get the errors of our "realistic" simulated camera: white noise of 8 mm per axis (the noise of a resting ball in that condition), 5 % lost images in gaps with a mean length of 6 images,
and a delay of 40 ms (a forecast of 0.5 s has to look 0.54 s ahead).  The reference stays the recorded position.

Rules, written before the first run:
  - Both filters learn again with this camera on the learning hits of the same event (one noise draw), same program, three starts, lowest learning error counts.
  - Tested on the 242 (2026) and 281 (2025) hits, three noise draws, mean per hit; the same noise for both filters.  Main comparison: slip +mu minus rolling +mu, 0.5 s ahead, intervals over whole matches (T.compare).
  - "The lead holds with a robot-like camera" if the interval is below zero at both events.  Everything is reported.
Usage: poor_camera.py learn YEAR FILTER START | table"""
import sys, json, time, glob; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[2]; A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import numpy as np, slipkf as K, step_10b_learn as L, real_data as RD, real_test as T
OUT = R / "outputs/review_poor_camera"; Y5 = R / "outputs/real_ball_2025"; J = json.loads((Y5 / "result.json").read_text()); NOISE, LOST, GAP, DELAY, HS = 0.008, 0.05, 6, 0.04, (0.2, 0.5, 1.0)


class names:
    def __init__(s, keep): s.keep = keep
    def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(s.keep) if (Path(p).parent / f"{k}.npz").exists()]


def hits(y, part):
    if y == "2026": RD.OFFSET, RD.glob = 12.0, glob; return RD.load_hits(T.OLD if part == "learn" else T.NEW)
    RD.OFFSET, RD.glob = J["offset_mm"], names(J["learning_matches" if part == "learn" else "test_matches"]); return RD.load_hits(Y5)


def worse(H, draw):
    """The same hits seen by the worse camera (own noise and gaps for every hit and draw)."""
    out = []
    for i, h in enumerate(H):
        g = np.random.default_rng([20261227, draw, i]); Z, use = h["Z"].copy(), h["use"].copy(); Z[use] += g.normal(0, NOISE, (use.sum(), 2)); k = 0; start = LOST / (GAP * (1 - LOST))
        while k < len(use):
            if g.random() < start: n = g.geometric(1 / GAP); use[k:k + n] = False; k += n
            else: k += 1
        if use.sum() < 2 or np.flatnonzero(use)[1] > 30: use = h["use"].copy()                    # the filter needs two images at the start
        Z[~use] = 0; out.append(h | dict(Z=Z, use=use))
    return out


def learn(y, f, j):
    OUT.mkdir(exist_ok=True); p = OUT / f"{y}_{f}_s{j}.json"; t = time.time()
    if p.exists(): return
    H = worse(hits(y, "learn"), 0); D = RD.build(H, (0.5 + DELAY,))[0]; tr = np.arange(len(H)); L.GEO = RD.GEO; L.BATCH = len(tr); v, on, r = L.learn(D, tr, tr, f, j, 200, 0.08, 1); th = {k: float(x) for k, x in K.to_params(v, on).items() if x}
    p.write_text(json.dumps(dict(train_mm=1000 * r["train_error"], at_bound=r["at_bound"], numbers=th))); print(f"{y} {f} start {j}: learning error {1000 * r['train_error']:.2f} mm, at a limit {r['at_bound']} ({time.time() - t:.0f} s)", flush=True)


def table():
    hs = tuple(h + DELAY for h in HS); store = {}
    for y in ("2026", "2025"):
        H = hits(y, "test"); m = np.array([h["match"] for h in H]); E = {}; z = np.load((T.NEW if y == "2026" else Y5) / "result.npz", allow_pickle=True); u = slice(None) if y == "2026" else z["kind"] == 0; old = {"roll+mu": z["E|roll+mu" if y == "2026" else "E|rolling"][u], "slip+mu": z["E|slip+mu" if y == "2026" else "E|ours"][u]}
        for f in ("roll+mu", "slip+mu"):
            q = [json.loads((OUT / f"{y}_{f}_s{j}.json").read_text()) for j in range(3)]; b = min(q, key=lambda r: r["train_mm"]); e = [1000 * K.launch_rms(b["numbers"], RD.build(worse(H, d), hs)[0], RD.GEO, f.startswith("slip"), threads=1) for d in (1, 2, 3)]; E[f] = np.nanmean(e, 0)
            print(f"{y} {f}: learning errors {[round(r['train_mm'], 1) for r in q]}; worse camera {np.nanmean(E[f], 0).round(1)} mm at 0.2 / 0.5 / 1.0 s, single draws at 0.5 s {[round(float(np.nanmean(x[:, 1])), 1) for x in e]}; camera of the league {np.nanmean(old[f], 0).round(1)}")
        for i, h in enumerate(HS): r = T.compare(E["slip+mu"][:, i], E["roll+mu"][:, i], m); print(f"   slip - rolling, {h} s: {r['difference']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}], better in {r['matches_better']} of {r['matches']} matches")
        store |= {f"{y}|{f}": E[f] for f in E} | {f"{y}|match": m}
    np.savez_compressed(OUT / "result.npz", **store)


if A[0] == "learn": learn(A[1], A[2], int(A[3]))
else: table()
