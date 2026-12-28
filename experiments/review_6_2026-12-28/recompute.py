"""Review 6: the main numbers of the paper again, from the stored error of every launch and hit, with own statistics (no program of the project is imported; no filter runs, no locked test is evaluated again).
New questions, which the paper does not answer yet: is the lead made by a few outliers (median, trimmed mean, share better by quarter of the difficulty)?
Run from ball_estimation/: python3 -I -B experiments/review_6_2026-12-28/recompute.py > logs/review6_recompute.log"""
import json, math, sys
import site; sys.path.insert(0, site.getusersitepackages())
import numpy as np


def signed_rank(d):
    """One-sided Wilcoxon signed-rank test (d < 0), normal approximation with the correction for ties, written from the definition."""
    d = d[np.isfinite(d) & (d != 0)]; n = len(d); a = np.abs(d); o = np.argsort(a, kind="stable"); r = np.empty(n); s = a[o]; i = 0; tie = 0.0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]: j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1; k = j - i + 1; tie += k ** 3 - k; i = j + 1
    w = r[d > 0].sum(); z = (w - n * (n + 1) / 4) / math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - tie / 48); return 0.5 * math.erfc(-z / math.sqrt(2))


def interval(d, groups=None, n=10000, seed=1):
    """95 % interval of the mean: single launches, or whole matches."""
    g = np.random.default_rng(seed)
    if groups is None: return np.percentile(np.array([d[g.integers(0, len(d), len(d))].mean() for _ in range(n)]), [2.5, 97.5])
    u, k = np.unique(groups, return_inverse=True); S, N = np.bincount(k, d), np.bincount(k); i = g.integers(0, len(u), (n, len(u))); return np.percentile(S[i].sum(1) / N[i].sum(1), [2.5, 97.5])


def flip(m):
    """Two-sided sign-flip test with the match as the unit (all sign patterns, up to 20 matches)."""
    n = len(m); t = abs(m.sum()); c = 0; bits = 1 << n; step = 1 << 16
    for a in range(0, bits, step): b = np.arange(a, min(a + step, bits)); s = np.where((b[:, None] >> np.arange(n)) & 1, 1.0, -1.0); c += (np.abs(s @ m) >= t - 1e-9).sum()
    return c / bits


def line(name, a, b, groups=None):
    o = np.isfinite(a) & np.isfinite(b); d = (a - b)[o]; g = None if groups is None else groups[o]; lo, hi = interval(d, g); t = np.sort(d)[int(.1 * len(d)):len(d) - int(.1 * len(d))].mean()
    print(f"  {name:52s} {b[o].mean():6.1f} -> {a[o].mean():6.1f} mm, {d.mean():+6.1f} [{lo:+.1f}, {hi:+.1f}], better {(d < 0).sum()} of {len(d)}, p = {signed_rank(d):.1e} | medians {np.median(b[o]):.1f} -> {np.median(a[o]):.1f}, median of the differences {np.median(d):+.1f}, mean without the 10 % largest and smallest {t:+.1f}")
    q = np.quantile(b[o], [0, .25, .5, .75, 1]); print("      by quarter of the error of the other filter:", "; ".join(f"{q[i]:.0f}-{q[i + 1]:.0f} mm: {d[(b[o] >= q[i]) & ((b[o] < q[i + 1]) | (i == 3))].mean():+.1f}" for i in range(4))); return d, g


F = lambda pair, c: {m: np.where(np.isfinite(np.array(e, float)), np.array(e, float), np.nan).mean(0) for m, e in json.load(open(f"outputs/step8/final_{pair}_{c}.json"))["errors"].items()}
ROLL = dict(ideal="roll+mu+E", noise="roll+mu", all_real="roll+mu", all_plane="roll+mu", dropout_silent_noisy="roll")
print("SIMULATION, final test, 0.5 s ahead"); P = {}
for c in ROLL: e = F("B_C", c); line(f"C, {c}: slip+mu against {ROLL[c]}", e["slip+mu"][:, 1], e[ROLL[c]][:, 1])
e = F("B_C", "all_real"); [line(f"C, all_real: slip+mu against {m}", e["slip+mu"][:, 1], e[m][:, 1]) for m in ("knet", "imm+mu", "res(roll+mu)", "gru+1500")]
for s in "DBA": e = F(f"B_{s}", "all_real"); line(f"{s}, all_real: slip+mu against roll+mu", e["slip+mu"][:, 1], e["roll+mu"][:, 1])

z6, z5 = np.load("outputs/real_ball_test/result.npz"), np.load("outputs/real_ball_2025/result.npz", allow_pickle=True); u = z5["kind"] == 0; m5 = z5["match"][u].astype(str)
print("\nREAL BALLS 2026 (242 hits)")
for n, a, b, j in (("0.5 s: slip+mu, roll+mu", "slip+mu", "roll+mu", 1), ("0.2 s", "slip+mu", "roll+mu", 0), ("1.0 s", "slip+mu", "roll+mu", 2), ("0.5 s: slip, roll", "slip", "roll", 1), ("0.5 s: slip+mu, imm", "slip+mu", "imm", 1)): d, g = line(n, z6[f"E|{a}"][:, j], z6[f"E|{b}"][:, j], z6["match"]); n.startswith("0.5 s: slip+mu, roll") and print(f"      matches better {sum(d[g == x].sum() < 0 for x in np.unique(g))} of {len(np.unique(g))}, sign-flip test over matches p = {flip(np.array([d[g == x].mean() for x in np.unique(g)])):.1e}")
for j, n in enumerate(("before the hit", "across the hit", "after the hit")): line(n, z6["P|slip+mu"][:, j], z6["P|roll+mu"][:, j], z6["match"])
print("\nREAL BALLS 2025 (281 hits)")
for n, a, b, j in (("0.5 s: ours, rolling", "ours", "rolling", 1), ("0.2 s", "ours", "rolling", 0), ("1.0 s", "ours", "rolling", 2), ("constants of 2026", "ours (2026)", "rolling (2026)", 1), ("extended, ours", "extended", "ours", 1)): d, g = line(n, z5[f"E|{a}"][u, j], z5[f"E|{b}"][u, j], m5); n.startswith("0.5 s: ours, rolling") and print(f"      matches better {sum(d[g == x].sum() < 0 for x in np.unique(g))} of {len(np.unique(g))}, sign-flip test over matches p = {flip(np.array([d[g == x].mean() for x in np.unique(g)])):.1e}")
for j, n in enumerate(("before the hit", "across the hit", "after the hit")): line(n, z5["P|ours"][u, j], z5["P|rolling"][u, j], m5)
c = np.load("outputs/review_constant_slip/result.npz", allow_pickle=True); print("\nCONSTANT SLIP"); line("2026: ours, constant", c["2026|ours"][:, 1], c["2026|constant"][:, 1], c["2026|match"].astype(str)); line("2025: ours, constant", c["2025|ours"][:, 1], c["2025|constant"][:, 1], c["2025|match"].astype(str)); line("C development: ours, constant", c["C|ours"][:, 1], c["C|constant"][:, 1])
