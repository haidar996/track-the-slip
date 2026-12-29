#!/usr/bin/env python3
"""Second calculation of the locked test with other programs, AFTER the evaluation (locked_test.py table).  It changes nothing and chooses nothing.
  Filter        ours: the program that was written from the text of the paper alone (review_paper_2026-12-27/from_the_paper.py).  Constant slip: the same program with the bounce written from the table in
                docs/constant_slip_test_design.md.  Neither uses slipkf.py.  They know the walls but not the box of the robot arm, so launches whose ball comes within 6 cm of the box are left out here.
  Scoring       written again from the definition in the rules.
  Statistics    signed-rank test and bootstrap written again (own ranks, normal approximation with correction for ties, other random numbers).
Usage: python3 -W ignore -B experiments/constant_slip_test/independent.py dev|test"""
import sys, json; sys.dont_write_bytecode = True
from pathlib import Path
from math import erfc, sqrt
name = sys.argv[1]; sys.argv = sys.argv[:1]; R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/review_paper_2026-12-27"), str(R / "experiments"), str(R)]
import numpy as np, from_the_paper as F
from dataset import CONDITIONS, apply_condition
from sensing.camera import Pinhole
F.L = 1.22; own = F.impact; BOX = (-0.041, 0.0, 0.143, 0.125); best = lambda pattern, key: min((json.loads(p.read_text()) for p in sorted(R.glob(pattern))), key=lambda r: r[key])["numbers"]


def constant(s, face, th):
    """Speed along the wall times c_t; slip = rho_n (away from the wall) and rho_t (along it) times the new speed; the spin before the bounce is not used."""
    v = np.c_[s[:, 2:4], np.zeros(len(s))]; vn = (v * face).sum(1, keepdims=True); e = np.clip(th["e_wall"] + s[:, [8]] - th["beta"] * vn, 0.05, 0.99); away, along = -e * vn * face, th["c_t"] * (v - vn * face)
    new, u = away + along, th["rho_n"] * away + th["rho_t"] * along; s = s.copy(); s[:, 2:4] = new[:, :2]; s[:, 5] = new[:, 0] - u[:, 0]; s[:, 4] = u[:, 1] - new[:, 1]; s[:, 6] = 0; return s


def errors(rec, th, law):
    """Launch by launch: root mean square distance of forecast and truth, 0.5 s after the arrival of the image, every 6th image, from 0.1 s after the first detection, true speed at least 0.05 m/s."""
    F.impact = law; th = dict(beta=0.0, k=0.0) | th; n, N = len(rec), len(rec[0]["t_capture"]); t = rec[0]["t_capture"]; Z = np.stack([np.nan_to_num(r["xy"]) for r in rec]); V = np.stack([r["valid"] for r in rec]).astype(bool)
    delay = rec[0]["t_arrival"][0] - t[0]; at = lambda r, k, x: np.array([np.interp(x, r["t_phys"], r[k][:, j]) for j in (0, 1)]); goal = np.stack([at(r, "pos", t + delay + 0.5).T for r in rec]); speed = np.stack([np.hypot(*at(r, "vel", t + delay)) for r in rec]); end = np.array([r["t_phys"][-1] for r in rec])
    seen = [np.flatnonzero(v) for v in V]; one, two = (np.array([q[i] if len(q) > 1 else N for q in seen]) for i in (0, 1)); s, P, sq, c = np.zeros((n, 9)), np.zeros((n, 9, 9)), np.zeros(n), np.zeros(n)
    for k in range(N):
        g = np.flatnonzero(two < k)
        if len(g):
            s[g], P[g] = F.step(s[g], P[g], np.full(len(g), t[k] - t[k - 1]), th); j = g[V[g, k]]
            if len(j): s[j], P[j] = F.update(s[j], P[j], Z[j, k], th)
        b = np.flatnonzero(two == k)
        if len(b): s[b], P[b] = F.start(Z[b, one[b]], Z[b, k], t[k] - t[one[b]], th)
        if k % 6: continue
        g = np.flatnonzero((two <= k) & (t[k] - t[np.minimum(one, N - 1)] >= 0.1) & (speed[:, k] >= 0.05) & (t[k] + delay + 0.5 <= end))
        if len(g):
            f = s[g].copy()
            for h, m in ((delay + 0.2, 20), (0.3, 30)):                       # steps of about 10 ms without noise
                for _ in range(m): f = F.move(f, np.full(len(g), h / m), th)[0]
            sq[g] += ((f[:, :2] - goal[g, k]) ** 2).sum(1); c[g] += 1
    F.impact = own; return 1000 * np.sqrt(sq / np.where(c, c, np.nan))


def signed_rank(d):
    """One-sided p for d < 0."""
    d = d[d != 0]; a = np.abs(d); o = np.argsort(a); r = np.empty(len(a)); r[o] = np.arange(1, len(a) + 1); u, inv, m = np.unique(a, return_inverse=True, return_counts=True); r = np.bincount(inv, r)[inv] / m[inv]; w, n = r[d > 0].sum(), len(d); z = (w - n * (n + 1) / 4) / sqrt(n * (n + 1) * (2 * n + 1) / 24 - (m ** 3 - m).sum() / 48); return erfc(-z / sqrt(2)) / 2


T = json.loads((R / "split_500.json").read_text()); ids = T["val"] + T["test"] if name == "dev" else list(range(500)); folder = R / ("outputs/raw_60hz_c_dev" if name == "dev" else "outputs/constant_slip_test/test/raw"); raw = [np.load(folder / f"launch_{i:04d}.npz") for i in ids]
rec = [apply_condition(Pinhole(3.0, 49.0, 480, 480), z, CONDITIONS["all_real"], (1000 if name == "dev" else 6_000_000_000) + i) for i, z in zip(ids, raw)]; near = np.array([(np.maximum(np.abs(z["pos"][:, 0] - BOX[0]) - BOX[2], np.abs(z["pos"][:, 1] - BOX[1]) - BOX[3]) < 0.06).any() for z in raw])
old = np.load(R / f"outputs/constant_slip_test/{name}/errors.npz"); FILTERS = {"ours": (best("outputs/step3/B_all_real/slip+mu_s?.json", "train_error"), own), "constant": (best("outputs/review_constant_slip/constant_sim_s?.json", "train_mm"), constant)}
from multiprocessing import Pool
def work(k): return k, errors(rec, *FILTERS[k])
with Pool(2) as pool: E = dict(pool.map(work, FILTERS))
for k, e in E.items(): o = old[f"all_real|{k}"][:, 1]; assert (np.isfinite(e) == np.isfinite(o)).all(); x = np.abs(e - o)[~near]; print(f"{k}: {np.isfinite(o[~near]).sum()} of {np.isfinite(o).sum()} scored launches stay away from the arm; mean here {np.nanmean(e[~near]):.2f}, in the test {np.nanmean(o[~near]):.2f} mm; difference per launch: median {np.nanmedian(x):.3f}, 95 % below {np.nanpercentile(x, 95):.2f}, largest {np.nanmax(x):.2f} mm")
g = np.random.default_rng(4711)
for t, d in (("launches away from the arm, second programs", (E["ours"] - E["constant"])[~near]), ("the same launches, errors of the test", (old["all_real|ours"] - old["all_real|constant"])[~near, 1]), ("all launches, errors of the test, second statistics", (old["all_real|ours"] - old["all_real|constant"])[:, 1])):
    d = d[np.isfinite(d)]; b = np.sort([d[g.integers(0, len(d), len(d))].mean() for _ in range(20000)]); print(f"{t}: ours - constant slip {d.mean():+.2f} mm [{b[499]:+.2f}, {b[19499]:+.2f}], better in {(d < 0).sum()} of {len(d)}, p = {signed_rank(d):.1e}")
