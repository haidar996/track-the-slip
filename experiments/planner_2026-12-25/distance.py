"""Can the new planner compare filters, if we measure the distance hand - ball when the fingers close, instead of 'lifted or not'?
Artificial estimator only (no compared filter), 13 development launches of simulator C, version 'fly', four sizes of the forecast error (1 = like the real filters) and perfect knowledge.
FIRST closing: before it every size had the same chance (a second attempt only happens after a miss).  No attempt = worst.   distance.py FOLDER (files e_METHOD.json of pilot.py)"""
import sys, json; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon, spearmanr
A = Path(sys.argv[1]); SIZE = (0.25, 0.5, 1, 2); R = {}
for z in SIZE:
    p = A / f"e_synthetic@{z}.json"
    if p.exists(): R[z] = {r["id"]: r for r in json.loads(p.read_text())["results"]}
have = sorted(R); ids = [i for i in next(iter(R.values())) if all(i in R[z] for z in have)]; big = 1e3
D = np.array([[(R[z][i]["offsets_mm"] or [big])[0] for z in have] for i in ids]); B = np.array([[R[z][i]["blind"] if R[z][i]["blind"] is not None else np.nan for z in have] for i in ids])
print("size of the error      " + "".join(f"{z:>9}" for z in have)); [print(f"  launch {i:3d}           " + "".join(f"{'  -' if x == big else f'{x:.0f}':>9}" for x in d)) for i, d in zip(ids, D)]
print("lifted                 " + "".join(f"{sum(bool(R[z][i]['success']) for i in ids):9d}" for z in have)); print("no attempt             " + "".join(f"{int((D[:, j] == big).sum()):9d}" for j in range(len(have))))
print("median distance (mm)   " + "".join(f"{np.median(D[:, j][D[:, j] < big]):9.0f}" for j in range(len(have)))); print("closer than 10 mm      " + "".join(f"{int((D[:, j] < 10).sum()):9d}" for j in range(len(have)))); print("median blind time (s)  " + "".join(f"{np.nanmedian(B[:, j]):9.2f}" for j in range(len(have))))
for a in range(len(have)):
    for b in range(a + 1, len(have)):
        d = np.minimum(D[:, a], 300) - np.minimum(D[:, b], 300); n = (d != 0).sum(); print(f"size {have[a]} against {have[b]}: smaller distance in {(d < 0).sum()} of {n} launches, one-sided Wilcoxon p {wilcoxon(d[d != 0], alternative='less').pvalue:.3f}")
x = np.repeat(np.log(have)[None], len(ids), 0); y = np.minimum(D, 300); ok = (D < big).all(1); print(f"launches with an attempt in every size: {ok.sum()}; rank correlation of size and distance over them {spearmanr(x[ok].ravel(), y[ok].ravel()).statistic:+.2f}")
# How many launches would a comparison of two real filters need?  log(distance) = place of the launch + slope * log(size) + scatter, from the launches with an attempt in every size.  Slip against rolling filter on C: 54.7 against 73.7 mm, that is a size of 0.74.
from math import log, sqrt
from scipy.stats import norm
Y = np.log(np.maximum(D[ok], 1)); X = np.log(np.array(have, float)); Xc = X - X.mean()
if ok.sum() >= 4 and len(have) >= 3:
    Yc = Y - Y.mean(1, keepdims=True); b = float((Yc * Xc).sum() / (ok.sum() * (Xc ** 2).sum())); r = Yc - b * Xc; sd = sqrt((r ** 2).sum() / (ok.sum() * (len(have) - 1) - 1)); rng = np.random.default_rng(0); q = []
    for _ in range(4000): j = rng.integers(0, len(Yc), len(Yc)); q.append(float((Yc[j] * Xc).sum() / (len(j) * (Xc ** 2).sum())))
    print(f"\nslope {b:.2f} [{np.quantile(q, .025):.2f}, {np.quantile(q, .975):.2f}] (1 = twice the error, twice the distance), scatter of one closing: factor {np.exp(sd):.1f}")
    for z, t in ((.74, "slip against rolling filter (0.74)"), (.5, "half the error")): need = lambda pw: ((1.645 + norm.ppf(pw)) * sd * sqrt(2) / (b * abs(log(z)))) ** 2; print(f"   {t}: launches with an attempt needed for 80 % chance to show it {need(.8):.0f}, for 95 % {need(.95):.0f}")
    print(f"   share of the launches with an attempt here: {np.mean(D < big):.2f}")
