"""Sudden changes of the velocity that no carpet can make: the velocity fitted to the 5 pictures before a moment and to the 5 pictures after it.  Carpet: at most about 4 m/s^2, that is 0.3 m/s in this comparison.
Prints every sudden change that is not the wall hit itself, with the nearest robot.  Run: python3 -W ignore -B kinks.py"""
import glob, os
import numpy as np
from real_data import load_hits, FOLDER, L
N, LIMIT = 5, 0.6


def kinks(t, x, limit=LIMIT):
    """List of (time, size m/s, speed before, speed after): local maxima of the velocity change above the limit."""
    n = len(t); d = np.zeros(n); V = np.zeros((n, 2, 2))
    for i in range(N - 1, n - N):
        a, b = slice(i - N + 1, i + 1), slice(i + 1, i + 1 + N)
        if t[i + N] - t[i - N + 1] > 0.18: continue                                              # a gap: no statement
        V[i, 0], V[i, 1] = np.polyfit(t[a], x[a], 1)[0], np.polyfit(t[b], x[b], 1)[0]; d[i] = np.hypot(*(V[i, 1] - V[i, 0]))
    out = []
    while d.max() > limit: i = int(d.argmax()); out.append(((t[i] + t[i + 1]) / 2, d[i], np.hypot(*V[i, 0]), np.hypot(*V[i, 1]), i)); d[np.abs(t - t[i]) < 0.09] = 0
    return sorted(out)


if __name__ == "__main__":
    H = load_hits(); u = sorted(set(h["match"] for h in H)); raw = {m: np.load(glob.glob(str(FOLDER / f"2026-*{m}*.npz"))[0]) for m in u}; hit, other = [], []
    for i, h in enumerate(H):
        R = raw[h["match"]]["robots"]; R = R[R[:, 0] == h["event"]]; T = R[:, 1]
        for t, s, a, b, k in kinks(h["td"], h["xd"]): (hit if abs(t) < 0.05 else other).append((i, t, s, a, b, *h["xd"][k]))
    print(f"wall hits found as a sudden change: {len(hit)} of {len(H)}; other sudden changes: {len(other)} in {len(set(o[0] for o in other))} hits")
    for i, t, s, a, b, x, y in other: side = min(L - abs(x), L - abs(y)); print(f"   hit {i:2d} m{u.index(H[i]['match'])} at {t:+.2f} s: change {s:.1f} m/s, speed {a:.2f} -> {b:.2f}, {100 * (L - x):.0f} cm from the wall, {100 * (L - abs(y)):.0f} cm from the side wall{'   <- second wall hit' if t > 0 and side < 0.03 else ''}")
    print("robot columns:", raw[u[0]]["robots"].shape, raw[u[0]]["robots"][:2].round(2).tolist())
