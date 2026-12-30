"""Do the real golf balls behave like a solid ball while they slide after a wall?  An analysis after the tests (review 8, 2026-12-30).  No filter takes part, nothing is learned.

Question.  A solid ball that slides without spin rolls in the end with 5/7 = 0.71 of its first speed.  For KICKED golf balls on carpet 0.58 (Rojas and Simon 2006) and about 0.6 (Weinmann et al. 2026) are reported.
All our values "spin that the ball keeps" and "slip in the images" use 5/7.  With a factor of 0.6 the speeds of 2026 (52 % after the wall, 33 % when it rolls again) would mean: the ball keeps no spin at all.

Test.  Two things are seen independently of each other (motion law of hop_spin.py; speeds, slide and hop are free numbers of the fit, 5/7 is not used in it), all as shares of the speed v towards the wall:
      j            the hop speed.  The friction at the wall that pushes the ball up takes spin:   w = 1 - 5/2 j                 (inertia of a solid ball; a golf ball is not hollow)
      out, roll    speed away from the wall right after it and when the ball rolls again:         roll = f out - (1 - f) w      (f: the factor of the floor)
  Together they give the factor of every hit:   f = (roll + w) / (out + w).

Rule, written before the program was run (known before: the medians out / roll / hop that stand in the paper, which give about 0.73 for 2026 and 0.71 for 2025):
  All test hits with v >= 1 m/s, median of f per event, 95 % interval by drawing whole matches (10 000 draws).  We say "like a solid ball" at an event only if the interval contains 5/7 AND excludes 0.60.
  Also reported: the hop that f = 0.60 and f = 0.58 would need, against the measured hop (difference with interval); the same f with the second measurement of the hop (only the motion ALONG the wall); f if the ball had
  a hollow or a lighter inertia (0.37 to 0.40).
Usage: floor_factor.py"""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[2]; S = R / "experiments/review_2026-12-27/hop_spin.py"
ns = {"__file__": str(S), "__name__": "hop_spin_functions"}; exec(compile(S.read_text().split("\nif sys.argv[1]")[0], str(S), "exec"), ns); np = ns["np"]
Z = np.load(R / "outputs/review_hop_spin/result.npz", allow_pickle=True); g = np.random.default_rng(8)


def factor(out, roll, j, beta=0.4): w = 1 - j / beta; return (roll + w) / (out + w)


def hop_needed(out, roll, f): return 0.4 * (1 - (f * out - roll) / (1 - f))


def ci(x, m, draws=10000):
    u = np.unique(m); I = [np.flatnonzero(m == a) for a in u]; b = [np.median(x[np.concatenate([I[k] for k in g.integers(0, len(u), len(u))])]) for _ in range(draws)]; return "%.3f [%.3f, %.3f]" % (np.median(x), *np.percentile(b, [2.5, 97.5]))


for y in (2026, 2025):
    H = [h for h in ns["hits"](y) if h["vn"] >= 1000]; out, roll, hop, m = (np.array([h[k] for h in H]) for k in ("out", "roll", "hop", "match")); assert np.allclose(hop, Z[f"{y}|hop"]) and (m == Z[f"{y}|match"]).all()
    print(f"\nRoboCup {y}: {len(H)} hits, {len(set(m))} matches.  Medians: out {np.median(out):.3f}, roll {np.median(roll):.3f}, hop {np.median(hop):.3f}, spin left by the hop {np.median(1 - 2.5 * hop):.3f}")
    f = factor(out, roll, hop); print(f"   factor of the floor f = {ci(f, m)}   middle half {np.percentile(f, 25):.3f} to {np.percentile(f, 75):.3f}   (solid ball 0.714)")
    for q in (0.60, 0.58): print(f"   f = {q}: spin left from the speeds {np.median((q * out - roll) / (1 - q)):+.3f}; hop needed {np.median(hop_needed(out, roll, q)):.3f}; needed minus measured {ci(hop_needed(out, roll, q) - hop, m)}")
    print(f"   f = 5/7: spin left from the speeds {np.median((5 / 7 * out - roll) * 3.5):+.3f}; hop needed {np.median(hop_needed(out, roll, 5 / 7)):.3f}; needed minus measured {ci(hop_needed(out, roll, 5 / 7) - hop, m)}")
    w, s = Z[f"{y}|second"], Z[f"{y}|which"]; print(f"   second measurement of the hop ({len(s)} hits): f = {ci(factor(out[s], roll[s], w), m[s])};  first measurement on the same hits {ci(f[s], m[s])}")
    print("   other inertia of the ball: " + ", ".join(f"{b:.2f}: f = {np.median(factor(out, roll, hop, b)):.3f} (this ball: {1 / (1 + b):.3f})" for b in (0.37, 0.40, 2 / 3)))
