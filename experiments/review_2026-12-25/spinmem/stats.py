"""Statistics of the filters with and without spin memory on the new real hits: 95 % intervals over whole matches, sign-flip test over matches"""
import sys, json, itertools
import numpy as np
S = "experiments/review_2026-12-25/spinmem"; z = np.load("outputs/real_ball_test/result.npz"); m = np.array([str(x) for x in z["match"]]); u = sorted(set(m)); rng = np.random.default_rng(3)
E = {"roll+mu": z["E|roll+mu"], "imm": z["E|imm"], "forgets the spin (r = 0)": np.load(f"{S}/real_forget.npy"), "keeps the spin (r = 1, ours)": z["E|slip+mu"], "learns r": np.load(f"{S}/real_free.npy")}
P = z["P|roll+mu"]; print("mean error 0.2 / 0.5 / 1.0 s (mm)"); [print(f"   {k:30s}", np.round(np.nanmean(v, 0), 1)) for k, v in E.items()]
def cmp(a, b, j=1):
    d = E[a][:, j] - E[b][:, j]; o = np.isfinite(d); Q = np.array([[d[o & (m == x)].sum(), (o & (m == x)).sum()] for x in u]); i = rng.integers(0, len(u), (20000, len(u))); c = np.percentile(Q[i, 0].sum(1) / Q[i, 1].sum(1), [2.5, 97.5]); F = np.array(list(itertools.product((1, -1), repeat=len(u)))[:1]) if False else rng.choice([-1, 1], (200000, len(u))); p = ((F @ Q[:, 0]) <= Q[:, 0].sum() + 1e-9).mean(); M = Q[:, 0] / Q[:, 1]
    print(f"   {('0.2 s', '0.5 s', '1.0 s')[j]}: {a} - {b}: {d[o].mean():+.1f} mm [{c[0]:+.1f}, {c[1]:+.1f}], p by matches {p:.1g}, better in {(d[o] < 0).sum()} of {o.sum()} hits, {(M < 0).sum()} of {len(M)} matches")
for a, b in (("forgets the spin (r = 0)", "roll+mu"), ("forgets the spin (r = 0)", "imm"), ("keeps the spin (r = 1, ours)", "forgets the spin (r = 0)"), ("learns r", "forgets the spin (r = 0)"), ("learns r", "keeps the spin (r = 1, ours)")): cmp(a, b)
q = json.load(open(f"{S}/real_free.json")); print("learned with free r:", {k: round(v, 3) for k, v in q.items() if v})
