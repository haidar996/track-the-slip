"""Is the comparison fair: does the path fit see the same pictures as the filter?  (Check after compare.py, 2026-12-29.)  Counts the pictures after the hit that both have at every scored forecast, and repeats the comparison without the hits in which they differ.
Run from ball_estimation/:  python3 -W ignore -B experiments/review_7_2026-12-29/same_pictures.py"""
import os; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import sys; sys.dont_write_bytecode = True; sys.argv = sys.argv[:1]
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import numpy as np, second_program as S
Z = np.load(S.R / "outputs/review_7/compare_test.npz", allow_pickle=True)
for y in ("2026", "2025"):
    H = S.recordings(y); more, bad = [], np.zeros(len(H), bool)
    for i, h in enumerate(H):
        for k, t, g in S.scored(h):
            if S.served(h, t): a = ((h["td"] > 0) & (h["td"] <= t + 1e-9)).sum(); b = (h["use"] & (h["t"] > 0) & (h["t"] <= t + 1e-9)).sum(); more.append(a - b); bad[i] |= a != b
    more = np.array(more); e = lambda k: np.where(bad, np.nan, Z[f"{y}|after|{k}"]); print(f"{y}: {len(more)} forecasts, in {(more != 0).sum()} of them the path fit sees {more[more != 0].min() if (more != 0).any() else 0} to {more.max()} more pictures than the filter ({bad.sum()} hits)")
    for a, b in (("path fit", "slip"), ("path fit", "slip+place")): r = S.stats(e(a) - e(b), Z[f"{y}|match"]); print(f"   without these hits: {a} - {b}: {np.nanmean(e(a)):.1f} against {np.nanmean(e(b)):.1f} mm, {r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}], better in {r[3]} of {r[4]} hits, two-sided p = {r[5]:.1e}")
