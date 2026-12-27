#!/usr/bin/env python3
"""Step 8: technical check of the camera recordings of one set, next to the development recordings.  No filter and no forecast is run, so it shows nothing about the result
of the final test: only if all files are there and readable, if the camera sees the ball as well as before, and if the launches follow the plan (10 launches for each speed).
  python3 experiments/step_15e_check_recordings.py --name final --sets C [--new-only]"""
import argparse, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
ap = argparse.ArgumentParser(); ap.add_argument("--name", default="final"); ap.add_argument("--sets", default="C"); ap.add_argument("--new-only", action="store_true", help="without the development recordings"); a = ap.parse_args(); sys.argv = sys.argv[:1]
import step_10b_learn as L
DEV = dict(A="raw_60hz_h3_f49_sq480_with_arm", B="raw_60hz_h3_f49_sq480_with_arm_mismatch", C="raw_60hz_c_dev", D="raw_60hz_d_dev")


def look(d, plan):
    F = sorted((root / "outputs" / d).glob("launch_????.npz")); rest = [p.name for p in (root / "outputs" / d).iterdir() if p not in F]; E, seen, speed, bad, wide, moving, bounces = [], [], [], [], 0.0, [], []
    for p in F:
        try: z = np.load(p); raw = {k: z[k] for k in z.files}
        except Exception as e: bad.append((p.name, type(e).__name__)); continue
        ok = np.isfinite(raw["uvz"]).all(1); r = L.apply_condition(L.CAM, raw, L.CONDITIONS["ideal"], 0); v = r["valid"]; go = np.hypot(*raw["true_v"].T) >= 0.05
        if len(ok) != 600 or not np.isfinite(raw["true_xy"]).all() or not np.isfinite(raw["pos"]).all(): bad.append((p.name, "frames or numbers missing"))
        E.append(1000 * np.hypot(*(r["xy"][v & go] - raw["true_xy"][v & go]).T)); seen.append(ok[go].mean() if go.any() else 1.0); speed.append(np.hypot(*raw["v0"])); wide = max(wide, np.abs(raw["pos"]).max()); moving.append(go.sum() / 60); bounces.append(len(raw["bounces"]))
    e = np.concatenate(E); u = np.array(speed); print(f"  {d}: {len(F)} recordings, unreadable or incomplete: {bad if bad else 'none'}, other files: {rest if rest else 'none'}")
    print(f"    camera error with the ideal camera: median {np.median(e):.2f} mm, 99 % below {np.percentile(e, 99):.1f} mm; ball seen in {100 * np.mean(seen):.1f} % of the pictures while it moves (worst launch {100 * min(seen):.0f} %)")
    print(f"    start speeds {u.min():.1f} to {u.max():.1f} m/s" + (f", 10 of each: {all(np.isclose(u, x).sum() == 10 for x in np.arange(1, 51) / 10)}" if plan else "") + f"; the ball moves {np.median(moving):.1f} s (median), {np.mean(bounces):.1f} bounces per launch; farthest point {wide:.2f} m from the middle (walls at 1.22 m)")


for s in a.sets.split(","):
    print(f"set {s}"); new = f"raw_60hz_{s.lower()}_{a.name}"; look(new, plan=len(list((root / "outputs" / new).glob("launch_????.npz"))) == 500)
    if not a.new_only: look(DEV[s], plan=False)
