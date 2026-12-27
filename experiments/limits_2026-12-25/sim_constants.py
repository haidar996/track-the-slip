"""Only the 90 OLD real hits (learning data). Reads stored constants, writes nothing. Question: do constants from a simulator with a GOOD camera work on real balls?"""
import sys, json, glob; sys.dont_write_bytecode = True
R = str(__import__('pathlib').Path(__file__).resolve().parents[2]); sys.path[:0] = [R + "/experiments/real_ball", R + "/experiments", R]
import numpy as np
from pathlib import Path
from real_data import load_hits, build, GEO
import slipkf as K
from real_learn import interval, folds
H = load_hits(); D = build(H, (0.2, 0.5, 1.0))[0]; m = np.array([h["match"] for h in H]); print(len(H), "old hits,", len(set(m)), "matches")
def best(p):
    r = [json.loads(Path(x).read_text()) for x in sorted(glob.glob(p))]; return min(r, key=lambda r: r["train_error"])["numbers"] if r else None
def err(th, f): return 1000 * K.launch_rms(th, D, GEO, f.startswith("slip"), threads=1)
E = {}
FO = folds(H)
for f in ("roll+mu", "slip+mu"):
    e = np.full((len(H), 3), np.nan)
    for i, te in FO.items():
        if i == "all": continue
        th = best(f"{R}/outputs/real_ball/learned_v2/{f}_fold{i}_s?.json"); e[te] = 1000 * K.launch_rms(th, D, GEO, f.startswith("slip"), ids=te, threads=1)
    E["real", f] = e
for s in ("A", "B", "C"):
    for c in ("ideal", "noise", "all_real", "all_plane", "dropout_silent_noisy"):
        for f in ("roll+mu", "slip+mu"):
            th = best(f"{R}/outputs/step3/{s}_{c}/{f}_s?.json")
            if th: E[f"{s} {c}", f] = err(th, f)
print("learned on                 roll+mu   slip+mu   difference, 0.5 s ahead [95 %]")
for k in dict.fromkeys(k for k, _ in E):
    if (k, "slip+mu") not in E: continue
    a, b = E[k, "roll+mu"][:, 1], E[k, "slip+mu"][:, 1]; d = b - a; o = np.isfinite(d); lo, hi = interval(d[o], m[o]); print(f"{k:26s} {np.nanmean(a):7.1f} {np.nanmean(b):9.1f}   {d[o].mean():+6.1f} [{lo:+.1f}, {hi:+.1f}]  better in {(d[o] < 0).sum()} of {o.sum()}, matches {sum(d[o][m[o] == x].mean() < 0 for x in set(m[o]))} of {len(set(m[o]))}")
