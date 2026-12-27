"""Can the walls be found from earlier bounces?  (limit 6)
A camera that is tilted or hangs too high sees the walls at a wrong place. Until now the filter did not know this.
Rule: from N earlier launches with the same camera, find the places where the ball turns (two straight lines through the 9 pictures before and after a turn, their crossing; the ball must be faster than 0.4 m/s before and 0.2 m/s after it). The median of these
places is the wall, one number for each of the four walls. Then all detections are stretched and shifted, for x and y separately, so that the four walls stand where the filter believes them (4 numbers, no truth of the simulator used).
Filters learned on B, nothing is learned again. Earlier launches: the first N of the random learning launches of C (never used for the test). Test: the 75 development-test launches of C, truth in real coordinates.
The first rule (6 pictures, 0.15 and 0.05 m/s) worked with the ideal camera and failed with the realistic one (logs/limits_walls_*_first_rule.log): camera noise makes false turns when a slow ball rolls along a wall. The new rule was
chosen on 50 learning launches, where the true wall is known (more than 20 mm wrong: 42 % of the turns before, 0 % now). A wall without any turn keeps its believed place.
One camera has ONE tilt direction for all launches: 8 directions, mean over them.          walls.py COND"""
import sys, json, time; sys.dont_write_bytecode = True
from pathlib import Path
R0 = Path(__file__).resolve().parents[2]; cond = sys.argv[1]; sys.argv = sys.argv[:1]; sys.path[:0] = [str(R0), str(R0 / "experiments")]
import numpy as np
import step_10b_learn as L, step_11f_residual as R, slipkf as K, step_13a_robust as S
from step_10c_table import boot
LIM = 1.22; W9 = 9; NS = (10, 25, 50, 100); earlier = [int(i) for i in np.random.default_rng(L.SEED).permutation(L.SPLIT["train"])[:max(NS)]]; test = L.SPLIT["test"]
def turns(r):
    """All turning places of one launch near a wall: (wall number 0..3 = +x -x +y -y, place)."""
    ok = r["valid"].astype(bool); t, p = r["t_capture"][ok], r["xy"][ok]; keep = np.r_[True, (np.diff(p, axis=0) != 0).any(1)]; t, p = t[keep], p[keep]; out = []
    for a in (0, 1):
        x = p[:, a]
        for k in range(W9, len(t) - W9):
            s = np.sign(x[k])
            if abs(x[k]) < LIM - 0.12 or x[k] * s < (x[k - W9:k + W9 + 1] * s).max() - 1e-12 or t[k + W9] - t[k - W9] > 0.4: continue
            b, c = np.polyfit(t[k - W9:k] - t[k], x[k - W9:k], 1), np.polyfit(t[k + 1:k + W9 + 1] - t[k], x[k + 1:k + W9 + 1], 1)
            if b[0] * s < 0.4 or c[0] * s > -0.2: continue
            tc = (c[1] - b[1]) / (b[0] - c[0]); 
            if abs(tc) < 0.03: out.append((2 * a + (s < 0), b[0] * tc + b[1]))
    return out
def calibrate(recs):
    T = [x for r in recs for x in turns(r)]; w = []
    for i in range(4): v = [y for j, y in T if j == i]; w.append(np.median(v) if v else LIM * (1 if i % 2 == 0 else -1))
    return np.array(w), len(T)
def fix(r, w): c, h = np.array([w[0] + w[1], w[2] + w[3]]) / 2, np.array([w[0] - w[1], w[2] - w[3]]) / 2; return dict(r, xy=(r["xy"] - c) / h * LIM)
num = {f: R.pick("B", cond, f)["numbers"] for f in ("roll+mu", "slip+mu")}
def score(recs): D = K.make_data(recs, L.HS3, L.prepare); return {f: 1000 * K.launch_rms(num[f], D, L.GEO, f.startswith("slip"))[:, 1] for f in num}
t0 = time.time(); A, B = R.records("C", cond, earlier), R.records("C", cond, test); dirs = [np.pi / 4 * k + 0.2 for k in range(8)]
C = {"camera as believed": [lambda r: r]} | {f"height +{100 * e:.0f} %": [lambda r, e=e: S.height(r, e)] for e in (.01, .02)} | {f"tilt {d} deg": [lambda r, d=d, x=x: S.tilt(r, d, x) for x in dirs] for d in (.25, .5)}
print(f"camera {cond}; error 0.5 s ahead (mm) on {len(test)} launches of C\n{'':20s} walls                     rolling    slip      slip - rolling [95 %]     walls found (largest difference to 100 launches)")
for name, cams in C.items():
    rows = {"not known": []} | {f"{n} launches": [] for n in NS}; off = {n: [] for n in NS}
    for cam in cams:
        a, b = [cam(r) for r in A], [cam(r) for r in B]; rows["not known"].append(score(b)); W = {n: calibrate(a[:n]) for n in NS}
        for n in NS: rows[f"{n} launches"].append(score([fix(r, W[n][0]) for r in b])); off[n].append((W[n][1], 1000 * np.abs(W[n][0] - W[100][0]).max(), W[n][0]))
    for k, v in rows.items():
        r, s = (np.mean([x[f] for x in v], 0) for f in ("roll+mu", "slip+mu")); d = boot(s - r); n = int(k.split()[0]) if k[0].isdigit() else 0
        extra = f"{np.mean([x[0] for x in off[n]]):.0f} turns, {max(x[1] for x in off[n]):.1f} mm" + (f"; walls {np.round(1000 * off[n][0][2]).astype(int)} mm" if n == 100 else "") if n else ""
        print(f"{name:20s} {('from ' if n else '') + k:22s} {np.nanmean(r):8.1f} {np.nanmean(s):8.1f}     {d[0]:+6.1f} [{d[1]:+.1f}, {d[2]:+.1f}]     {extra}", flush=True)
print(f"{time.time() - t0:.0f} s")
