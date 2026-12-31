"""Review 9 (2026-12-31): three facts about the hits of the 20 test matches of RoboCup 2026 that the text of the paper needs, from stored fits (nothing is fitted or forecast).

1  The hits that were left out ONLY because the ball did not roll freely before the wall: how many brake too hard (1 m/s2 or more), how many get faster (0.4 m/s2 or more)?  Rule: slide_folder in experiments/real_ball_2025/test25.py.
2  The 43 free sliding balls of the later test (docs/sliding_test_results.md) are chosen from the braking ones by the same rule plus "undisturbed": are their matches the same, and is no match asked for more balls than it has?
3  How obliquely do the 242 useful hits arrive?  (angle between the path and the wall)
Run from ball_estimation/:  python3 -B experiments/review_9_2026-12-31/hits_left_out.py          (a few seconds; writes outputs/review_9/hits_left_out.json)"""
import json
from collections import Counter
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[2]; brake, faster, angle = Counter(), Counter(), []
for f in sorted((R / "outputs/real_ball_test/fits").glob("*.npz")):
    z = np.load(f); c = {n: i for i, n in enumerate(z["keys"])}; M = z["M"]
    if not len(M): continue
    g = lambda n: M[:, c[n]]; b, use = g("a_before"), set(g("event")[g("useful") == 1]); seen = np.round(g("seen_before") + g("seen_after"), 3)
    rest = (np.abs(g("stop")) < 100) & (g("goal") != 1) & (g("seen_before") > .8) & (g("seen_after") > .8) & (g("robot") > 200) & (g("height") < 40) & (g("vn") >= 600); new = rest & ~((b > -1000) & (b < 400)) & ~np.isin(g("event"), list(use))
    best = lambda ok, e: (lambda i: i[np.lexsort((g("cam")[i], -seen[i]))[0]])(np.flatnonzero(ok & (g("event") == e)))          # with several cameras the one that saw most of the hit
    for e in np.unique(g("event")[new]): (brake if b[best(new, e)] <= -1000 else faster)[f.stem[8:]] += 1
    for e in use: i = best(g("useful") == 1, e); angle.append(np.degrees(np.arctan2(g("vn")[i], abs(g("vl")[i]))))
m = Counter(np.load(R / "outputs/real_ball_sliding/result.npz")["match"].tolist()); a = np.array(angle); short = lambda s: s.replace("2026-07-", "")
OUT = dict(left_out=sum(brake.values()) + sum(faster.values()), brake=sum(brake.values()), faster=sum(faster.values()), matches=len(set(brake) | set(faster)), matches_brake=len(brake), test_balls=sum(m.values()), test_matches=len(m),
           test_balls_fit_in=all(short(k) in {short(x): 0 for x in brake} and n <= {short(x): v for x, v in brake.items()}[short(k)] for k, n in m.items()), hits=len(a), smallest_angle_to_the_wall=float(a.min()))
print(f"left out only because the ball did not roll freely: {OUT['left_out']} hits in {OUT['matches']} matches; {OUT['brake']} brake too hard ({OUT['matches_brake']} matches), {OUT['faster']} get faster")
print(f"test on sliding balls: {OUT['test_balls']} balls in {OUT['test_matches']} matches; every match has at least as many braking balls: {OUT['test_balls_fit_in']}")
print(f"{OUT['hits']} useful hits; the most oblique one comes at {a.min():.1f} degrees to the wall; next ones {np.sort(a)[1:4].round(1).tolist()}")
(R / "outputs/review_9").mkdir(parents=True, exist_ok=True); (R / "outputs/review_9/hits_left_out.json").write_text(json.dumps(OUT, indent=1))
