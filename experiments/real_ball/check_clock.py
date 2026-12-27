"""Are the picture times in the logs right?  A camera takes pictures at a constant rate, and every picture has a number.  Test: rolling balls (0.3 s before the wall), smooth curve through the positions,
once with the times of the log and once with a regular clock (straight line through time against picture number).  The better clock leaves the smaller rest.  Run: python3 -W ignore -B check_clock.py"""
import numpy as np
from real_data import load_hits
H = load_hits(); u = sorted(set(h["match"] for h in H)); J, E, M, S = [], [], [], []
for h in H:
    n = np.arange(len(h["t"])); reg = np.polyval(np.polyfit(n, h["t"], 1), n); j = h["t"] - reg; k = np.flatnonzero(h["use"]); w = k[(reg[k] > -0.33) & (reg[k] < -0.03)]
    if len(w) < 12: continue
    v = np.polyfit(reg[w], h["Z"][w], 1)[0]; e = v / np.hypot(*v); a, c = h["Z"][w] @ e, h["Z"][w] @ np.array([-e[1], e[0]]); f = lambda t, y: 1000 * np.sqrt(((y - np.polyval(np.polyfit(t - t.mean(), y, 2), t - t.mean())) ** 2).sum() / (len(t) - 3))
    J.append(1000 * j); E.append((f(h["t"][w], a), f(reg[w], a), f(reg[w], c))); M.append(u.index(h["match"])); S.append(np.hypot(*v))
E, M, S = np.array(E), np.array(M), np.array(S); A = np.abs(np.concatenate(J)); print(f"{len(E)} hits.  Difference between the log times and a regular clock: median {np.median(A):.2f} ms, 90 % {np.percentile(A, 90):.2f}, 99 % {np.percentile(A, 99):.2f}, largest {A.max():.1f} ms")
print("rest of the smooth curve (mm, median): along the path with log times", np.median(E[:, 0]).round(2), "| with the regular clock", np.median(E[:, 1]).round(2), "| across the path", np.median(E[:, 2]).round(2), f"| regular clock better in {(E[:, 1] < E[:, 0]).sum()} of {len(E)}")
for m in range(len(u)): s = M == m; j = np.concatenate([x for x, y in zip(J, M) if y == m]); print(f"   m{m}: {s.sum():2d} hits, time error std {j.std():.2f} ms, largest {np.abs(j).max():.1f}; rest along: log {np.median(E[s, 0]):.2f}, regular {np.median(E[s, 1]):.2f}, across {np.median(E[s, 2]):.2f} mm")
f = S > 1.7; print(f"fast balls (over 1.7 m/s, {f.sum()}): log {np.median(E[f, 0]):.2f}, regular {np.median(E[f, 1]):.2f}, across {np.median(E[f, 2]):.2f} mm")
