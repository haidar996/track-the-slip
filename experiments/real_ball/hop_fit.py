"""Do the fast real balls hop after the wall? Two-step law plus hops, seen by a camera at a known place.
In the air there is no braking; at every landing the braking of the flight comes at once (same total as on the ground). New numbers: vertical speed after the wall and the share of it that is left after each landing."""
import sys, os; sys.path.insert(0, "/home/haidar/.local/lib/python3.10/site-packages"); sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from wall_physics import one, two, fit, AFTER, A_ROLL
G = 9810.0; m = np.load(sys.argv[2]); info = dict(eval(s) for s in m["info"]); CAM = eval(info["camera_xyz_and_pixels"]); L, W = info["length"] / 2 + info["boundary_goal_line"], info["width"] / 2 + info["boundary"]
z = np.load(sys.argv[1]); M, keys, path, name = z["M"], list(z["keys"]), z["path"], z["names"]; D = {k: M[:, i] for i, k in enumerate(keys)}; big = 2e4; walls = [(0, 1, L), (0, -1, L), (1, 1, W), (1, -1, W)]


def height(t, vz, ef):
    """height above the ground and the 'braking clock': time that counts for the friction (it stands still in the air and jumps at a landing)"""
    h, clock, a = np.zeros_like(t), t.copy(), 0.0
    for _ in range(6):
        T = 2 * vz / G
        if T < 0.012: break
        s = (t >= a) & (t < a + T); u = t[s] - a; h[s] = vz * u - 0.5 * G * u ** 2; clock[s] = a; a += T; vz *= ef
    return h, clock


def hop(cam):                                                                                 # cam: (n, l, height) of the camera in the coordinates of this wall
    def f(q, t):
        p0, u, A, ts, vz, ef = q[:2], q[2:4], q[4:6], q[6], q[7], q[8]; g = np.linspace(0, max(t[-1], 1e-3), 400); h, c = height(g, vz, ef); s = np.minimum(c, ts); v = u - np.outer(s, A)
        w = u - A * ts; sp = np.hypot(*w) + 1e-9; r = np.clip(c - ts, 0, sp / A_ROLL); v = v - np.outer(A_ROLL * r, w / sp); x = p0 + np.vstack([[0, 0], np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(g)[:, None], 0)])
        x = x + (x - cam[:2]) * (h / (cam[2] - 21.5 - h))[:, None]; return np.c_[np.interp(t, g, x[:, 0]), np.interp(t, g, x[:, 1])]
    return f


good = np.flatnonzero((D["seen_before"] > .8) & (D["seen_after"] > .8) & (D["robot"] > 200) & (-D["vn"] > 300) & (D["a_before"] > -1000) & (D["a_before"] < 400)); good = good[np.argsort(D["t"][good])]
print("wall cam  speed in  braking before | error [mm] on unseen pictures: one step, two steps, two steps + hops | first hop: speed up [m/s], height [cm], time [s] | right after, rolling (share of the speed in) | spin kept")
for h in good:
    p = path[path[:, 0] == h]; b = p[:, 1] > 1e-6; T, Q = p[b, 1], p[b, 2:4]; u = (Q[4] - Q[0]) / (T[4] - T[0]); ax, sg, pos = walls[int(D["wall"][h])]; C = CAM[int(D["cam"][h])]; cam = np.array([pos - 21.5 - sg * C[ax], C[1 - ax], C[2]], float); vin = -D["vn"][h]; H = hop(cam)
    base = [np.r_[Q[0] - u * T[0], u, A, 0.0, ts] for A in (2000.0, 4000.0) for ts in (0.12, 0.3)]; lo, hi, sc = [-big] * 4 + [-9000] * 2 + [0.01], [big] * 4 + [9000] * 2 + [AFTER], np.r_[50, 50, 500, 500, 2000, 2000, 0.1]
    F = [(one, lambda t, q: fit(one, [np.r_[Q[0] - u * T[0], u, 300.0]], [-big] * 4 + [0], [big] * 4 + [9000], t, q, np.array([50, 50, 500, 500, 500.0]))), (two, lambda t, q: fit(two, base, lo, hi, t, q, sc)),
         (H, lambda t, q: fit(H, [np.r_[s, vz, 0.5] for s in base[::3] for vz in (0.1 * vin, 0.3 * vin)], lo + [0, 0], hi + [2500, 0.9], t, q, np.r_[sc, 300, 0.3]))]
    cv = [np.sqrt(np.mean([((g(f(T[i::2], Q[i::2])[0], T[1 - i::2]) - Q[1 - i::2]) ** 2).mean() for i in (0, 1)])) for g, f in F]; q = F[2][1](T, Q)[0]; e = q[2:4] - q[4:6] * q[6]
    print(f"  {name[int(D['wall'][h])]}  {D['cam'][h]:.0f}   {vin / 1000:5.2f}     {D['a_before'][h] / 1000:6.2f}     |  {cv[0]:5.2f}  {cv[1]:5.2f}  {cv[2]:5.2f}   |  {q[7] / 1000:5.2f} ({q[7] / vin:.2f} of speed in)  {q[7] ** 2 / 2 / G / 10:4.1f}  {2 * q[7] / G:.3f}  |  {q[2] / vin:.2f}  {e[0] / vin:.2f}   braking {np.hypot(*q[4:6]) / 1000:.2f} m/s2 for {q[6]:.2f} s  |  {(q[2] - 1.4 * e[0]) / .4 / vin:5.2f}")
