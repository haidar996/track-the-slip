"""Review 6, follow-up of when.py, part ANGLE.  Seen first (classes fixed before that run): in hits at more than 45 degrees to the normal of the wall the slip filter is better than the learned constant slip at BOTH events (-5.9 and -5.1 mm), in the other
two classes it is not.  Is that real?  Rules, written before this run (2026-12-28):
  1. Both events together, whole matches are drawn (stratified by event).  Classes 0-20, 20-45, 45-90 degrees; p from a two-sided sign-flip test with the match as unit; Holm over the three classes.  "Sign of a real effect" = Holm p < 0.05 and interval without zero.
  2. The border must not matter: the same with the borders 30, 35, 40, 50, 55, 60 degrees.  All are shown.
  3. No outlier: median of the differences and the mean without the largest and smallest 10 %.
  4. Does the physics fit?  By our law the contact point stops sliding along the wall unless the friction limit is reached; the limit is reached at oblique hits.  Shown per class: share of hits in which the limit is reached (law with the learned
     constants of the event, ball that rolls before the hit).  If the limit is reached in none of the oblique hits, the friction law cannot be the reason.
This stays an analysis after the tests whatever comes out.  Run from ball_estimation/: python3 -W ignore -B experiments/review_6_2026-12-28/angle.py   (a few seconds; reads outputs/review_6/when_*.npz)"""
import sys, json; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; Z = {y: np.load(R / f"outputs/review_6/when_{y}.npz") for y in ("2026", "2025")}; read = lambda p: json.loads(Path(p).read_text())
TH = {"2026": read(R / "experiments/real_ball/locked_numbers.json")["slip+mu"]["numbers"], "2025": min((read(R / f"outputs/real_ball_2025/learned/none_s{j}.json") for j in range(3)), key=lambda r: r["train_mm"])["numbers"]}
speed = {"2026": np.load(R / "outputs/real_ball_test/result.npz")["speed"], "2025": (lambda z: z["speed"][z["kind"] == 0])(np.load(R / "outputs/real_ball_2025/result.npz", allow_pickle=True))}
d, g, m, y, lim = (np.concatenate(x) for x in zip(*[(Z[k]["E|slip"] - Z[k]["E|constant"], Z[k]["angle"], np.array([f"{k} {q}" for q in Z[k]["match"]]), np.full(len(Z[k]["match"]), k), (lambda a, v, t: (t["mu_w"] * (1 + t["e_wall"] - t["beta"] * v) * v / np.hypot(v * np.tan(np.radians(a)), v)) < 2 / 7)(Z[k]["angle"], speed[k], {"beta": 0.0} | TH[k])) for k in Z]))
ok = np.isfinite(d) & np.isfinite(g); d, g, m, y, lim = (x[ok] for x in (d, g, m, y, lim)); print(f"{len(d)} hits of {len(set(m))} matches; slip filter minus constant slip, 0.5 s ahead: {d.mean():+.2f} mm")


def test(s, seed=1, n=20000):
    r = np.random.default_rng(seed); D = np.zeros(n); N = np.zeros(n); T = []
    for k in ("2026", "2025"): q = s & (y == k); u, i = np.unique(m[q], return_inverse=True); S, C = np.bincount(i, d[q]), np.bincount(i); j = r.integers(0, len(u), (n, len(u))); D += S[j].sum(1); N += C[j].sum(1); T.append(S)
    T = np.concatenate(T); f = r.choice((-1.0, 1.0), (100000, len(T))) @ T; p = (np.sum(np.abs(f) >= abs(T.sum()) - 1e-9) + 1) / 100001; lo, hi = np.percentile(D / N, [2.5, 97.5]); x = np.sort(d[s]); c = int(.1 * len(x)); return d[s].mean(), lo, hi, p, len(T), np.median(x), x[c:len(x) - c].mean()


C = [((g >= a) & (g < b), f"{a} to {b} degrees") for a, b in ((0, 20), (20, 45), (45, 91))]; T = [test(s) for s, _ in C]; o = np.argsort([t[3] for t in T]); h, H = 0.0, {}
for k, i in enumerate(o): h = max(h, min(1.0, (3 - k) * T[i][3])); H[i] = h
for i, ((s, n), t) in enumerate(zip(C, T)): print(f"  {n:16s} {s.sum():3d} hits, {t[4]} matches: {t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}], better in {(d[s] < 0).sum()}, p = {t[3]:.4f} (Holm {H[i]:.4f}); median {t[5]:+.1f}, without the largest and smallest 10 % {t[6]:+.1f}; friction limit reached in {100 * lim[s].mean():.0f} %; by event " + ", ".join(f"{k}: {d[s & (y == k)].mean():+.1f} ({(s & (y == k)).sum()} hits, limit {100 * lim[s & (y == k)].mean():.0f} %)" for k in ("2026", "2025")))
print("other borders:"); [print(f"  above {b}: {(g >= b).sum():3d} hits {t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}] p = {t[3]:.4f}, median {t[5]:+.1f}      below: {u[0]:+.1f} [{u[1]:+.1f}, {u[2]:+.1f}]") for b in (30, 35, 40, 45, 50, 55, 60) for t, u in [(test(g >= b), test(g < b))]]
rank = lambda v: np.argsort(np.argsort(v)); print(f"rank correlation of angle and difference: {np.corrcoef(rank(g), rank(d))[0, 1]:+.2f}; 2026 {np.corrcoef(rank(g[y == '2026']), rank(d[y == '2026']))[0, 1]:+.2f}, 2025 {np.corrcoef(rank(g[y == '2025']), rank(d[y == '2025']))[0, 1]:+.2f}")
