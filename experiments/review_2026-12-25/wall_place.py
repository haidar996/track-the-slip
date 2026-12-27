"""Where do the real balls turn, compared with the wall in the filter?  And does the lead depend on it?  Usage: wall_place.py"""
import sys, json
import numpy as np
sys.path[:0] = ["experiments/real_ball", "experiments", "."]; import real_test as T, real_data as RD; L = RD.L
for name, folder in (("old", T.OLD), ("new", T.NEW)):
    H = RD.load_hits(folder); o = []
    for h in H: s = (h["td"] > -0.1) & (h["td"] < 0.15); o.append(1000 * (h["xd"][s, 0].max() - L) if s.any() else np.nan)
    o = np.array(o); m = np.array([h["match"] for h in H]); sp = np.array([h["speed"] for h in H]); print(f"{name}: {len(H)} hits; turning point minus wall of the filter (mm), 5/25/50/75/95 %: {np.round(np.nanpercentile(o, [5, 25, 50, 75, 95]), 0)}; within 20 mm: {100 * np.mean(np.abs(o) < 20):.0f} %; slow half (< {np.median(sp):.1f} m/s) {np.round(np.nanpercentile(o[sp < np.median(sp)], [25, 50, 75]))}, fast half {np.round(np.nanpercentile(o[sp >= np.median(sp)], [25, 50, 75]))}")
z = np.load(T.NEW / "result.npz"); r, s, i = (z[f"E|{f}"][:, 1] for f in ("roll+mu", "slip+mu", "imm")); P = {f: z[f"P|{f}"] for f in ("roll+mu", "slip+mu")}
for lab, k in (("wall right within 20 mm", np.abs(o) < 20), ("wall wrong by more than 20 mm", np.abs(o) >= 20)): print(f"   {lab}: {k.sum()} hits: roll+mu {r[k].mean():.1f}, imm {i[k].mean():.1f}, slip+mu {s[k].mean():.1f} mm, difference to roll+mu {(s - r)[k].mean():+.1f}; over the hit {np.nanmean(P['roll+mu'][k, 1]):.1f} -> {np.nanmean(P['slip+mu'][k, 1]):.1f}")
