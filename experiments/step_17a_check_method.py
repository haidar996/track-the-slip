#!/usr/bin/env python3
"""Paper (2026-12-24): do the equations of docs/paper_method_draft.md describe the filter that we really use?
The equations are written here a second time, exactly as they stand in the text (vectors, cross products, no look at slipkf_core.cpp), and compared with slipkf.py:
  1  motion for 0.5 s from random states (bounces at walls, corners and the arm box included), both laws
  2  start of the filter from two detections
  3  one picture: predicted mean and covariance (Jacobian by numerical differences) and the update, both laws
Numbers of the filters: learned on B, all_real and ideal.  Runs in about a minute."""
import ctypes, math, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]; sys.argv = sys.argv[:1]
import slipkf as K
import step_11f_residual as R
G, L, BOX = 9.81, 1.22, (-0.041, 0.0, 0.143, 0.125); C = K._core; P = K._p; D = ctypes.c_double


def cross(a, b): return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def floor(s, h, q, slip):
    """Equations (1) to (4)."""
    x, y, vx, vy, wx, wy, wz, l, d = s
    if slip:
        ux, uy = vx - wy, vy + wx; u = math.hypot(ux, uy)                                             # (1)
        if u > 1e-10:
            T = min(h, 2 * u / (7 * q["mu_s"] * G)); ax, ay = -q["mu_s"] * G * ux / u, -q["mu_s"] * G * uy / u      # (2), (3)
            x += vx * T + ax * T * T / 2; y += vy * T + ay * T * T / 2; vx += ax * T; vy += ay * T; wx += 2.5 * ay * T; wy -= 2.5 * ax * T
            if T >= h: return [x, y, vx, vy, wx, wy, wz, l, d]
            h -= T
    v = math.hypot(vx, vy)
    if v > 1e-10:
        a = math.exp(l) * (1 + q["k"] * v); T = min(h, v / a); f = 1 - a * T / v; x += vx * (1 + f) / 2 * T; y += vy * (1 + f) / 2 * T; vx *= f; vy *= f       # (4)
    return [x, y, vx, vy, -vy, vx, wz, l, d] if slip else [x, y, vx, vy, wx, wy, wz, l, d]


def impact(s, m, e0, q, slip):
    """Equations (5) to (8); m = unit vector from the ball to the face."""
    x, y, vx, vy, *w, l, d = s; v = [vx, vy, 0.0]; m = [m[0], m[1], 0.0]; vn = max(0.0, vx * m[0] + vy * m[1]); e = min(0.99, max(0.05, e0 + d - q["beta"] * vn))      # (5)
    if slip:
        c = [a + b for a, b in zip(v, cross(w, m))]; cn = sum(a * b for a, b in zip(c, m)); u = [a - cn * b for a, b in zip(c, m)]; U = math.sqrt(sum(a * a for a in u))       # (6)
        g = min(2 / 7, q["mu_w"] * (1 + e) * vn / U) if U > 1e-10 else 0.0; J = [-g * a for a in u]; w = [a + 2.5 * b for a, b in zip(w, cross(m, J))]                   # (7), (8)
        return [x, y, vx - (1 + e) * vn * m[0] + J[0], vy - (1 + e) * vn * m[1] + J[1], *w, l, d]
    tx, ty = -m[1], m[0]; vt = q["c_t"] * (vx * tx + vy * ty); return [x, y, -e * vn * m[0] + vt * tx, -e * vn * m[1] + vt * ty, *w, l, d]


def step(s, h, q, slip):
    """One step of the hybrid motion: floor, then the walls x and y, then the arm box."""
    old = s; s = floor(s, h, q, slip)
    for a in (0, 1):
        o = 1.0 if s[a] >= 0 else -1.0
        if s[a] * o > L and s[2 + a] * o > 0:                                                         # behind the wall: go back to the moment of the impact, bounce, go on
            T = (s[a] * o - L) / (s[2 + a] * o); s = [s[0] - s[2] * T, s[1] - s[3] * T, *s[2:]]; s = impact(s, (o, 0.0) if a == 0 else (0.0, o), q["e_wall"], q, slip); s = [s[0] + s[2] * T, s[1] + s[3] * T, *s[2:]]
    cx, cy, hx, hy = BOX; lo, hi = (cx - hx, cy - hy), (cx + hx, cy + hy)
    if all(lo[i] < old[i] < hi[i] for i in (0, 1)): return None                                       # the estimate is inside the box: special rule, not compared here
    enter, leave, ax = -math.inf, math.inf, 0
    for i in (0, 1):
        dd = s[i] - old[i]; dd = dd if abs(dd) > 1e-12 else 1e-12; a, b = sorted(((lo[i] - old[i]) / dd, (hi[i] - old[i]) / dd)); leave = min(leave, b)
        if a > enter: enter, ax = a, i
    if not (0 < enter < 1 and enter < leave): return s
    m = [0.0, 0.0]; m[ax] = 1.0 if s[ax] > old[ax] else -1.0; hit = [old[i] + (s[i] - old[i]) * enter for i in (0, 1)]; s = impact([*hit, *s[2:]], m, q["e_arm"], q, slip); r = (1 - enter) * h
    return [s[0] + s[2] * r, s[1] + s[3] * r, *s[2:]]


def random_state(r, roll=None):
    """A ball somewhere outside the arm box; it slides, or it rolls exactly (roll = True)."""
    while True:
        p = r.uniform(-1.2, 1.2, 2)
        if abs(p[0] - BOX[0]) > BOX[2] + 0.01 or abs(p[1] - BOX[1]) > BOX[3] + 0.01: break
    a, b = r.uniform(0, 2 * np.pi, 2); v = r.uniform(0, 5) * np.array([np.cos(a), np.sin(a)]); u = (r.uniform(0, 3) if roll is None or not roll else 0.0) * np.array([np.cos(b), np.sin(b)])
    return np.array([*p, *v, u[1] - v[1], v[0] - u[0], r.uniform(-3, 3), math.log(r.uniform(0.1, 1.5)), r.uniform(-0.2, 0.2)])


def main():
    r = np.random.default_rng(17)
    for cond in ("all_real", "ideal"):
        for f in ("slip+mu+E", "roll+mu+E"):
            q = K.default(*({"slip+mu+E": (True, True, True), "roll+mu+E": (False, True, True)}[f])) | R.pick("B", cond, f)["numbers"]; slip = f[0] == "s"; th = K._th(q); geo = K.geometry(L, BOX); worst = 0.0; hits = 0
            for _ in range(1000):                                                                     # 1: motion for 0.5 s in steps of 10 ms
                s0 = random_state(r, r.random() < 0.5); a = s0.copy(); C.slipkf_move(P(a), D(0.5), 50, P(th), P(geo), int(slip)); s = list(s0)
                for _ in range(50):
                    s = step(s, 0.01, q, slip)
                    if s is None: break
                if s is None: continue
                hits += abs(math.atan2(s[3], s[2]) - math.atan2(s0[3], s0[2])) > 0.5; worst = max(worst, 1000 * np.abs(np.array(s[:4]) - a[:4]).max())
            print(f"{cond:9s} {f:10s} motion 0.5 s, 1000 random states ({hits} of them bounce): largest difference {worst:.1e} mm or mm/s", end="; ")
            w0 = wm = wc = wr = 0.0; kink = n = nr = 0
            for t in range(400):
                z1 = r.uniform(-1, 1, 2); z2 = z1 + r.uniform(-0.08, 0.08, 2); dt = 1 / 60; S, Q = np.zeros(9), np.zeros((9, 9)); C.slipkf_start(P(z1), P(z2), D(dt), P(th), int(slip), P(S), P(Q))      # 2: start
                v = (z2 - z1) / dt; A = np.array([[0.0, -1.0], [1.0, 0.0]]); V = 2 * q["sigma"] ** 2 / dt ** 2 + 0.05 ** 2; c = q["sigma"] ** 2 / dt; I = np.eye(2); M, E = np.zeros(9), np.zeros((9, 9)); M[:2], M[2:4], M[7] = z2, v, math.log(q["a0"])
                E[:2, :2], E[2:4, 2:4] = q["sigma"] ** 2 * I, V * I; E[:2, 2:4] = c * I; E[2:4, :2] = c * I; E[7, 7], E[8, 8] = q["s_l"] ** 2, q["s_E"] ** 2
                if slip:
                    g = 1 - q["s_m"]; M[4:6] = g * A @ v; E[4:6, 4:6] = (g * g * V + (q["s0"] * np.hypot(*v) + 0.02) ** 2) * I; E[4:6, 2:4] = g * V * A; E[2:4, 4:6] = E[4:6, 2:4].T; E[4:6, :2] = g * c * A; E[:2, 4:6] = E[4:6, :2].T; E[6, 6] = 0.05 ** 2
                w0 = max(w0, np.abs(S - M).max(), np.abs(Q - E).max() / np.abs(E).max())
                roll = t % 2 == 0; s0 = random_state(r, roll); B = r.normal(0, 1, (9, 9)) * np.array([.03, .03, .2, .2, .3, .3, .3, .3, .05])[:, None]; Q0 = B @ B.T / 9; Q0 = (Q0 + Q0.T) / 2; h = dt; f0 = step(list(s0), h, q, slip)      # 3: one picture
                if f0 is None: continue
                J = np.zeros((9, 9)); bad = False
                for j in range(9):
                    ep = 1e-6 * np.eye(9)[j]; up, dn = (step(list(s0 + o * ep), h, q, slip) for o in (1, -1))
                    if up is None or dn is None: bad = True; break
                    up, dn = np.array(up), np.array(dn); J[:, j] = (up - dn) / 2e-6; bad |= np.abs((up - np.array(f0)) - (np.array(f0) - dn)).max() > 2e-9
                if bad and not (slip and roll): kink += 1; continue
                fl = floor(list(s0), h, q, slip); hit = np.abs(np.array(f0) - np.array(fl)).max() > 1e-12; N = np.zeros((9, 9)); v2 = s0[2] ** 2 + s0[3] ** 2; N[:2, :2] = q["q"] * h ** 3 / 3 * I; N[:2, 2:4] = N[2:4, :2] = q["q"] * h ** 2 / 2 * I
                N[2:4, 2:4] = (q["q"] * h + hit * q["sig_b"] ** 2 * v2) * I; N[7, 7] = q["q_mu"] * h; N[8, 8] = hit * q["q_E"]
                if slip: N[4:6, 4:6] = (q["q_w"] * h + hit * q["sig_w"] ** 2 * v2) * I; N[6, 6] = hit * q["sig_w"] ** 2 * v2
                M, E = np.array(f0), J @ Q0 @ J.T + N; z = M[:2] + r.normal(0, 0.01, 2); H = np.eye(2, 9); W = E @ H.T @ np.linalg.inv(H @ E @ H.T + q["sigma"] ** 2 * I); M = M + W @ (z - H @ M); E = E - W @ H @ E; M[7], M[8] = np.clip(M[7], -4, 1.5), np.clip(M[8], -0.45, 0.3)
                S, Q = s0.copy(), Q0.copy(order="C"); C.slipkf_frame(P(S), P(Q), D(h), P(z), 1, P(th), P(geo), int(slip), 1); er = np.abs(Q - E).max() / np.abs(E).max()
                if slip and roll: nr += 1; wr = max(wr, er)                                           # exactly rolling: the derivative has a small kink; the filter must use the mean of both sides
                else: n += 1; wc = max(wc, er)
                wm = max(wm, np.abs(S - M).max())
            print(f"start: {w0:.1e}; one picture, {n + nr} random cases ({kink} left out: a jump next to the state): mean {wm:.1e}, covariance {wc:.1e} (relative)" + (f", for {nr} exactly rolling balls {wr:.1e}" if nr else ""), flush=True)


if __name__ == "__main__": main()
