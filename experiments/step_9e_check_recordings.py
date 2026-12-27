#!/usr/bin/env python3
"""Step 2, last check: are the camera recordings of simulator C complete and good enough to learn from?  No filter is used.
Checked for every launch: file readable, camera setting, motion identical to the simulated truth, true position of each frame, no invalid numbers.
Reported next to set B (same launches): error of the ideal detection, missing frames, and where the large errors are.
Usage: python3 experiments/step_9e_check_recordings.py [--dir raw_60hz_c_dev] [--truth truth_c_dev]"""
import argparse, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root))
from sensing.camera import Pinhole
OUT, REF, cam, BASE = root / "outputs", "raw_60hz_h3_f49_sq480_with_arm_mismatch", Pinhole(3.0, 49.0, 480, 480), (np.array([-0.041, 0.0]), np.array([0.113, 0.095]))


def frames(d, i):
    """Errors (mm), true positions, height and flags of the frames in which the ball moves (>= 0.05 m/s)."""
    z = np.load(OUT / d / f"launch_{i:04d}.npz"); go = np.hypot(*z["true_v"].T) >= 0.05; u, xy = z["uvz"][go], z["true_xy"][go]; ok = np.isfinite(u).all(1)
    e = np.full(len(u), np.nan); e[ok] = [1000 * np.hypot(*(np.asarray(cam.back_project(*q)) - p)) for q, p in zip(u[ok], xy[ok])]
    h = np.interp(z["frame_t"][go], z["t_phys"], z["pos_z"]) - 0.03 if "pos_z" in z.files else np.zeros(len(u)); return z, e, xy, h


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="raw_60hz_c_dev"); ap.add_argument("--truth", default="truth_c_dev"); a = ap.parse_args()
    ids = [i for i in range(500) if (OUT / a.dir / f"launch_{i:04d}.npz").exists()]; bad, R = [], {a.dir: [], REF: []}
    for i in ids:
        for d in R:
            z, e, xy, h = frames(d, i); R[d].append((np.full(len(e), i), e, xy, h))
            if d == REF: continue
            t = np.load(OUT / a.truth / f"launch_{i:04d}.npz"); s = (float(z["cam_height"]), float(z["cam_fovy"]), int(z["cam_w"]), int(z["cam_rows"]), float(z["fps"])); at = np.stack([np.interp(z["frame_t"], z["t_phys"], z["pos"][:, j]) for j in (0, 1)], 1)
            c = dict(camera=s == (3.0, 49.0, 480, 480, 60.0), motion=np.array_equal(z["pos"], t["pos3"][:, :2].astype(np.float32)) and np.array_equal(z["pos_z"], t["pos3"][:, 2].astype(np.float32)),
                     frame_positions=np.abs(at - z["true_xy"]).max() < 1e-3 * max(1.0, 4 * np.hypot(*z["v0"])), numbers=all(np.isfinite(z[k]).all() for k in ("pos", "vel", "true_xy", "true_v", "frame_t")), frames=len(z["frame_t"]) == 600)
            bad += [(i, k) for k, v in c.items() if not v]
    print(f"{len(ids)} of 500 launches recorded; problems: {bad if bad else 'none'}")
    for d, r in R.items():
        n, e, xy, h = (np.concatenate(x) for x in zip(*r)); m = ~np.isfinite(e); big = np.nan_to_num(e) > 4; dist = np.hypot(*np.maximum(np.abs(xy - BASE[0]) - BASE[1], 0).T); q = np.percentile(e[~m], (50, 95, 99, 100))
        print(f"  {d}: {len(e)} moving frames; error of the ideal detection 50 / 95 / 99 / 100 %: {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f} / {q[3]:.1f} mm; above 4 mm {100 * big.mean():.2f} %; missing {100 * m.mean():.2f} %")
        for name, k in (("errors above 4 mm", big), ("missing frames", m)):
            if k.any(): print(f"      {name}: {k.sum()} in {len(set(n[k]))} launches, distance from the arm base 50 / 100 %: {np.median(dist[k]):.2f} / {dist[k].max():.2f} m, share while the ball is more than 5 mm above the floor {100 * (h[k] > 0.005).mean():.0f} %")
        if h.any(): print(f"      error while the ball is more than 5 mm above the floor ({100 * (h > 0.005).mean():.2f} % of the frames): median {np.nanmedian(e[h > 0.005]):.2f}, 95 % {np.nanpercentile(e[h > 0.005], 95):.2f} mm")


if __name__ == "__main__": main()
