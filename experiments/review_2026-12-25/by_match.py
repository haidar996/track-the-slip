"""Extra check with the match as the unit: sign-flip test over the matches (all sign patterns, or 400 000 random ones), one-sided.  Usage: by_match.py FOLDER"""
import sys, itertools
import numpy as np
z = np.load(sys.argv[1] + "/result.npz"); m = np.array([str(x) for x in z["match"]]); E, P, W = (lambda n: z["E|" + n]), (lambda n: z["P|" + n]), z["law"]; u = sorted(set(m)); rng = np.random.default_rng(3)
def flip(S): k = len(S); F = np.array(list(itertools.product((1, -1), repeat=k))) if k <= 14 else np.r_[[np.ones(k)], rng.choice([-1, 1], (400000, k))]; t = F @ S; return (t <= S.sum() + 1e-9).mean()
print(f"{len(m)} hits in {len(u)} matches (hits per match: {sorted([int((m == x).sum()) for x in u], reverse=True)})")
for n, a, b in (("PRIMARY slip+mu against roll+mu, 0.5 s", E("slip+mu")[:, 1], E("roll+mu")[:, 1]), ("1 the same, 0.2 s", E("slip+mu")[:, 0], E("roll+mu")[:, 0]), ("2 slip against roll, 0.5 s", E("slip")[:, 1], E("roll")[:, 1]), ("3 after the hit, 0.5 s", P("slip+mu")[:, 2], P("roll+mu")[:, 2]), ("4 motion law", W[:, 1], W[:, 0]), ("5 slip+mu against imm, 0.5 s", E("slip+mu")[:, 1], E("imm")[:, 1]), ("  slip+mu against roll+mu, 1.0 s", E("slip+mu")[:, 2], E("roll+mu")[:, 2])):
    d = a - b; o = np.isfinite(d); g = [d[o & (m == x)] for x in u]; g = [x for x in g if len(x)]; S = np.array([x.sum() for x in g]); M = np.array([x.mean() for x in g]); print(f"   {n:40s} mean over hits {d[o].mean():+6.1f} mm, p by matches {flip(S):.2g}; mean of the match means {M.mean():+6.1f} mm, p {flip(M):.2g}; better in {(M < 0).sum()} of {len(M)} matches")
