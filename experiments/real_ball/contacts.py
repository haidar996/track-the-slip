"""Sudden changes BEFORE the wall hit, split into the part along the path and the part across it, with the nearest robot (in the pictures of the cameras and in the tracker).
The carpet can only brake a ball: it cannot push it to the side or make it faster.  Run: python3 -W ignore -B contacts.py"""
import glob
import numpy as np
from real_data import load_hits, FOLDER, L
from kinks import N, kinks
from read_matches import walls_of
import json
H = load_hits(); u = sorted(set(h["match"] for h in H)); raw = {m: np.load(glob.glob(str(FOLDER / f"2026-*{m}*.npz"))[0]) for m in u}
print("columns saved per match:", {k: raw[u[0]][k].shape for k in raw[u[0]].files if k != "info"})
for i, h in enumerate(H):
    t, x = h["td"], h["xd"]; w = raw[h["match"]]; R = w["robots"]; R = R[R[:, 0] == h["event"]][:, 1:]; b = w["balls"]; b = b[b[:, 0] == h["event"]][:, 1:]
    for tk, s, a, c, k in kinks(t, x, 0.35):
        if tk > -0.05: continue
        p, q = np.polyfit(t[k - N + 1:k + 1], x[k - N + 1:k + 1], 1)[0], np.polyfit(t[k + 1:k + 1 + N], x[k + 1:k + 1 + N], 1)[0]; e = p / np.hypot(*p); d = q - p; along, across = d @ e, abs(d @ np.array([-e[1], e[0]])); wall = min(L - x[k, 0], L - abs(x[k, 1]))
        T = h["t0"] + tk if "t0" in h else None
        print(f"hit {i:2d} m{u.index(h['match'])} {tk:+.2f} s: along {along:+.2f}, across {across:.2f} m/s, speed {a:.2f} -> {c:.2f}, {100 * wall:4.0f} cm from the nearest wall")
