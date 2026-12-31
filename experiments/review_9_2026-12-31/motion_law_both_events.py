"""Review 9 (2026-12-31): does a real ball slide after the bounce?  Answered without any filter, at both events, from stored fits (nothing is fitted again).

Two motion laws were fitted to every second image after a hit (experiments/real_ball/all_hits.py): "rolls at once" and "slides, then rolls"; both may hop.  Error = on the images in between (both ways).
2026: this is locked secondary test 4 of the first real-ball test (outputs/real_ball_test/result.json); it must come out the same here.  2025: the same calculation on the useful hits of the second test, an analysis after the tests.
Same hits and same camera as the filters: with several cameras the one that saw most of the hit (as law_errors in experiments/real_ball/real_test.py).
Run from ball_estimation/:  python3 -B experiments/review_9_2026-12-31/motion_law_both_events.py          (a few seconds; writes outputs/review_9/motion_law.json and the single errors of all hits, motion_law.npz)"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

R = Path(__file__).resolve().parents[2]; OUT, ALL = {}, {}
OLD = json.loads((R / "outputs/real_ball_test/result.json").read_text())["secondary"]["4  motion law on unseen pictures: slides then rolls against rolls at once"]


def hits(folder, keep):
    """One row per useful hit (match, error 'rolls at once', error 'slides, then rolls') in mm."""
    out = []
    for f in sorted((R / folder / "fits").glob("*.npz")):
        if keep is not None and f.stem not in keep: continue
        z = np.load(f); c = {n: i for i, n in enumerate(z["keys"])}; M = z["M"]; M = M[M[:, c["useful"]] == 1]
        for e in np.unique(M[:, c["event"]]):
            v = M[M[:, c["event"]] == e]; seen = np.round(v[:, c["seen_before"]] + v[:, c["seen_after"]], 3); v = v[np.lexsort((v[:, c["cam"]], -seen))[0]]; out.append((f.stem, v[c["e1"]], v[c["e2"]]))
    return np.array([o[0] for o in out]), np.array([o[1:] for o in out], float)


for year, folder in (("2026", "outputs/real_ball_test"), ("2025", "outputs/real_ball_2025")):
    J = json.loads((R / folder / "result.json").read_text()); m, W = hits(folder, set(J["test_matches"]) if year == "2025" else None); d = W[:, 1] - W[:, 0]; ALL |= {f"match_{year}": m, f"rolls_at_once_{year}": W[:, 0], f"slides_then_rolls_{year}": W[:, 1]}
    u, i = np.unique(m, return_inverse=True); S, N = np.bincount(i, d), np.bincount(i); r = np.random.default_rng(20261231); j = r.integers(0, len(u), (10000, len(u))); lo, hi = np.percentile(S[j].sum(1) / N[j].sum(1), (2.5, 97.5))
    q = dict(hits=len(d), matches=len(u), rolls_at_once=W[:, 0].mean(), slides_then_rolls=W[:, 1].mean(), difference=d.mean(), low=lo, high=hi, hits_better=int((d < 0).sum()), matches_better=int((S < 0).sum()), p=float(wilcoxon(d, alternative="less").pvalue), median=np.median(W, 0).tolist()); OUT[year] = q
    print(f"{year}: {q['hits']} hits of {q['matches']} matches; error on unseen images {q['rolls_at_once']:.2f} (rolls at once) and {q['slides_then_rolls']:.2f} mm (slides, then rolls); {q['difference']:+.2f} [{lo:+.2f}, {hi:+.2f}]; better in {q['hits_better']} hits and {q['matches_better']} matches; p = {q['p']:.1e}; medians {q['median'][0]:.2f} and {q['median'][1]:.2f}")
a = OUT["2026"]; assert a["hits"] == OLD["hits"] and abs(a["rolls_at_once"] - OLD["b"]) < 1e-9 and abs(a["slides_then_rolls"] - OLD["a"]) < 1e-9 and a["hits_better"] == OLD["hits_better"]; print("2026: the same as the locked test")
(R / "outputs/review_9").mkdir(parents=True, exist_ok=True); (R / "outputs/review_9/motion_law.json").write_text(json.dumps(OUT, indent=1)); np.savez(R / "outputs/review_9/motion_law.npz", **ALL)
