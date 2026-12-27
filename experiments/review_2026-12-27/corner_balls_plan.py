"""How many corner balls could the match files give that we have NOT used?  Uses the public file list (sizes) and the rate of corner_balls.py; nothing is downloaded.
Arrivals per match depend on the file size (means of our 52 matches).  Rate: 3 usable corner balls in 1794 arrivals (5 with slightly softer rules).
Power of a one-sided test (5 %): gain and spread as in simulator C (31.9 and 43.3 mm), or gain 25 mm and spread 70 mm if real balls scatter more.   Run with: python3 corner_balls_plan.py"""
import json, glob, os
from pathlib import Path
import numpy as np
from scipy.stats import norm, chi2
R = Path(__file__).resolve().parents[2]; LINES = [l.split(",") for l in (R / "docs/real_ball_match_files.csv").read_text().split("\n")[1:] if l]; name = lambda p: p.split("/")[-1].replace(".log.gz", "").replace("ô", "o"); size = {name(c[2]): int(c[3]) / 1e6 for c in LINES}
A = np.array([(size[os.path.basename(f)[:-4]], len(np.unique(np.load(f)["events"][:, 0]))) for d in ("real_ball", "real_ball_test", "real_ball_2025") for f in glob.glob(str(R / f"outputs/{d}/20*.npz"))]); cls = lambda s: 0 if s < 100 else 1 if s < 200 else 2
per = [A[[cls(s) == k for s in A[:, 0]], 1].mean() for k in range(3)]; print("arrivals per match, files below 100 / 100 to 200 / above 200 MB:", np.round(per, 1))
F = {}
for k, v in json.loads((R / "experiments/limits_2026-12-25/events.json").read_text()).items():
    for p, s in v:
        if k[:4] in ("2023", "2024", "2025", "2026") and name(p) not in size and (name(p) not in F or s / 1e6 < F[name(p)][1]): F[name(p)] = (k, s / 1e6)      # 26 matches are on the server twice: the smaller copy counts
F = list(F.values()); lo, hi = chi2.ppf(.025, 6) / 2, chi2.ppf(.975, 8) / 2
def row(text, G):
    a = sum(per[cls(s)] for _, s in G); n = 3 * a / 1794; pw = lambda g, s, m: 100 * norm.cdf(g / s * m ** .5 - 1.645)
    print(f"{text:32s} {len(G):4d} files {sum(s for _, s in G) / 1e3:5.1f} GB, {a:6.0f} arrivals, usable corner balls {n:3.0f} (95 % range of the rate: {lo * a / 1794:.0f} to {hi * a / 1794:.0f}; softer rules {5 * a / 1794:.0f}), power {pw(31.9, 43.3, n):.0f} % as in simulator C, {pw(25, 70, n):.0f} % with more scatter")
row("all unused files since 2023", F); row("files of 100 to 200 MB", [f for f in F if 100 <= f[1] < 200]); row("files of 100 to 300 MB", [f for f in F if 100 <= f[1] < 300])
for k in sorted({f[0] for f in F}): row(k, [f for f in F if f[0] == k])
