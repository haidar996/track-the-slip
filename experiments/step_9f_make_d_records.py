#!/usr/bin/env python3
"""Step 4 / 5: camera records of simulator D (pooltool) without rendering.  A pixel sees the ball when its ray hits the sphere (exact pinhole geometry of the
locked camera, 480 x 480, 49 degrees, 3 m); the detection is the mean of these pixels and the depth of the pixel in the middle, as in sensing/camera.py.
In the rendered pictures light and smoothed edges move this mean a little: a linear function of the position (fitted on 60 launches of C) and a random part of
0.06 pixels (gives the same size of error as the pictures).  Both are added (random part: one stream per launch, unchanged while the ball rests).
  check   the same code on launches of C against the RENDERED detections of C (frames away from the arm)
  make    outputs/truth_d_dev -> outputs/raw_60hz_d_dev_computed (same fields as the other sets)
  compare the computed detections of D against the rendered ones (step_9c_render_truth.py -> outputs/raw_60hz_d_dev), picture by picture
D has no arm.  All methods believe in the arm box, so launches of D that come near the box are left out of the comparison (free_of_box)."""
import json, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root)); H, W, FOV, R = 3.0, 480, 49.0, 0.03; F = (W / 2) / np.tan(np.radians(FOV) / 2); C0 = (W - 1) / 2; BOX = (-0.041, 0.0, 0.143, 0.125)
COEF = np.array(json.loads((root / "outputs" / "d_shift_fit.json").read_text())) if (root / "outputs" / "d_shift_fit.json").exists() else None      # made by "check"


def detect(p):
    """(u, v, depth) of a ball with its centre at p = (x, y, z)."""
    c = np.array([p[0], -p[1], H - p[2]]); u0, v0 = C0 + F * c[0] / c[2], C0 + F * c[1] / c[2]; u, v = np.meshgrid(np.arange(int(u0) - 9, int(u0) + 11), np.arange(int(v0) - 9, int(v0) + 11)); u, v = u.ravel(), v.ravel(); k = (u >= 0) & (u < W) & (v >= 0) & (v < W); u, v = u[k], v[k]
    d = np.stack([(u - C0) / F, (v - C0) / F, np.ones(len(u))], 1); dd = (d ** 2).sum(1); dc = d @ c; q = dc ** 2 - dd * (c @ c - R * R); m = q > 0
    if m.sum() < 3: return np.full(3, np.nan)
    a, b = u[m].mean(), v[m].mean(); depth = (dc - np.sqrt(np.where(m, q, 0))) / dd; i = np.flatnonzero((u == int(round(a))) & (v == int(round(b)))); return np.array([a, b, depth[i[0]] if len(i) and m[i[0]] else depth[m].min()])


def shift(P, seed):
    """Shift of the detected centre (pixels) by light and smoothed edges for the positions P (n, 2) of one launch."""
    g = np.random.default_rng([20261224, seed]).normal(0, 0.06, (len(P), 2)); moved = np.r_[True, np.abs(np.diff(P, axis=0)).max(1) > 1e-7]; g = g[np.maximum.accumulate(np.where(moved, np.arange(len(P)), 0))]; return np.c_[np.ones(len(P)), P] @ COEF + g


def free_of_box(pos): return not ((np.abs(pos[:, 0] - BOX[0]) < BOX[2] + 0.01) & (np.abs(pos[:, 1] - BOX[1]) < BOX[3] + 0.01)).any()


def rows(ids, step=7):
    """Position, launch, rendered detection, computed detection, depth of the ball centre; pictures of C away from the arm."""
    out = []
    for i in ids:
        r = np.load(root / f"outputs/raw_60hz_c_dev/launch_{i:04d}.npz"); z = np.interp(r["frame_t"], r["t_phys"], r["pos_z"])
        for k in range(0, 600, step):
            if not np.isnan(r["uvz"][k, 0]) and np.hypot(*r["true_xy"][k]) >= 0.45: out.append((*r["true_xy"][k], i, *r["uvz"][k], *detect((*r["true_xy"][k], z[k])), H - z[k]))      # nearer to the centre the arm hides or cuts the ball
    return np.array(out)


def check():
    global COEF
    a = rows(range(150, 190)); COEF = np.linalg.lstsq(np.c_[np.ones(len(a)), a[:, :2]], a[:, 3:5] - a[:, 6:8], rcond=None)[0]; (root / "outputs" / "d_shift_fit.json").write_text(json.dumps(COEF.tolist())); b = rows(range(100, 130)); s = b[:, 9:10]
    err = lambda uv: 1000 * np.hypot((uv[:, 0] - C0) * s[:, 0] / F - b[:, 0], -(uv[:, 1] - C0) * s[:, 0] / F - b[:, 1]); d = np.abs(b[:, 3:5] - b[:, 6:8]); sh = np.concatenate([shift(b[b[:, 2] == i, :2], int(i)) for i in np.unique(b[:, 2])]); q = lambda x: "{:.2f} / {:.2f} / {:.2f}".format(*np.percentile(x, (50, 95, 99)))
    print(f"{len(b)} pictures of C (not used for the fit): computed against rendered centre, 50 / 95 / 99 %: {q(d)} pixels (1 pixel = 5.7 mm); depth {q(1000 * np.abs(b[:, 5] - b[:, 8]))} mm"); print(f"position error 50 / 95 / 99 %: rendered {q(err(b[:, 3:5]))} mm, computed {q(err(b[:, 6:8]))} mm, computed with shift {q(err(b[:, 6:8] + sh))} mm")


def make():
    SPLIT = json.loads((root / "split_500.json").read_text())                                   # D is never used for learning: only validation and development-test launches
    out = root / "outputs" / "raw_60hz_d_dev_computed"; out.mkdir(exist_ok=True); free = []
    for i in sorted(SPLIT["val"] + SPLIT["test"]):
        f = out / f"launch_{i:04d}.npz"; r = np.load(root / f"outputs/truth_d_dev/launch_{i:04d}.npz"); c = np.load(root / f"outputs/raw_60hz_c_dev/launch_{i:04d}.npz"); t = r["t_phys"] if "t_phys" in r.files else 0.002 * np.arange(1, 5001); ft = c["frame_t"]; P = r["pos3"]
        if free_of_box(P[:, :2]): free.append(i)
        if f.exists(): continue
        at = np.stack([np.interp(ft, t, P[:, j]) for j in range(3)], 1); V = np.stack([np.interp(ft, t, r["vel3"][:, j]) for j in (0, 1)], 1); tmp = out / f"launch_{i:04d}.tmp.npz"
        np.savez_compressed(tmp, t_phys=t, pos=P[:, :2], vel=r["vel3"][:, :2], pos_z=P[:, 2], spin=r["spin"], bounces=r["bounces"], frame_t=ft, uvz=np.array([detect(p) for p in at]) + np.c_[shift(at[:, :2], i), np.zeros(len(at))], true_xy=at[:, :2], true_v=V, p0=r["p0"], v0=r["v0"], mu=np.nan, e=np.nan, **{k: c[k] for k in ("fps", "T", "cam_height", "cam_fovy", "cam_w", "cam_rows")}, **{k: r[k] for k in r.files if k.startswith("phys_")}); tmp.rename(f)
    (out / "free_of_box.json").write_text(json.dumps(free)); print(f"D: {len(list(out.glob('launch_*.npz')))} launches, {len(free)} never come near the arm box")


def compare():
    a, b = root / "outputs/raw_60hz_d_dev_computed", root / "outputs/raw_60hz_d_dev"; ids = [i for i in json.loads((a / "free_of_box.json").read_text()) if (b / f"launch_{i:04d}.npz").exists()]; du, dz, ec, er, lost, dt = [], [], [], [], [0, 0], 0.0
    pos = lambda r, z: 1000 * np.hypot((r["uvz"][:, 0] - C0) * z / F - r["true_xy"][:, 0], -(r["uvz"][:, 1] - C0) * z / F - r["true_xy"][:, 1])
    for i in ids:
        c, r = (np.load(d / f"launch_{i:04d}.npz") for d in (a, b)); assert len(c["uvz"]) == len(r["uvz"]); nc, nr = np.isnan(c["uvz"][:, 0]), np.isnan(r["uvz"][:, 0]); lost[0] += int((nc & ~nr).sum()); lost[1] += int((nr & ~nc).sum()); k = ~nc & ~nr
        dt = max(dt, np.abs(c["frame_t"] - r["frame_t"]).max(), np.abs(c["true_xy"] - r["true_xy"]).max()); du.append(np.abs(c["uvz"][k, :2] - r["uvz"][k, :2])); dz.append(1000 * np.abs(c["uvz"][k, 2] - r["uvz"][k, 2])); z = H - np.interp(r["frame_t"], r["t_phys"], r["pos_z"]); ec.append(pos(c, z)[k]); er.append(pos(r, z)[k])
    q = lambda x: " / ".join(f"{v:.2f}" for v in np.percentile(np.concatenate(x), (50, 95, 99)))
    print(f"{len(ids)} launches of D, {sum(len(x) for x in dz)} pictures; largest difference of picture times and true positions {dt:.1e}; ball only missing in the computed / rendered pictures: {lost[0]} / {lost[1]}\ncomputed against rendered, 50 / 95 / 99 %: centre {q(du)} pixels, depth {q(dz)} mm; position error: computed {q(ec)} mm, rendered {q(er)} mm")


if __name__ == "__main__": dict(check=check, make=make, compare=compare)[sys.argv[1]]()
