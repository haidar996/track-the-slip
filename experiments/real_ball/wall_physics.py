"""Which wall hits of the real ball are clean, and how does the ball move after them?
For every turning point: coordinates n (away from the wall, into the field) and l (along the wall), time 0 = contact. Units: mm, s.
Two motion laws are fitted to the positions after the contact:
  one step : the ball rolls at once and only slows down gently                       (5 numbers)
  two steps: the ball first slides (strong, constant braking), then it rolls         (7 numbers)
Run with: python3 -I wall_physics.py match1.npz physics1.npz"""
import sys, os; sys.path.insert(0, "/home/haidar/.local/lib/python3.10/site-packages"); sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import least_squares
from wall_hits import tracks
BEFORE, AFTER, NEAR, A_ROLL = 0.25, 0.50, 200.0, 320.0      # s before, s after, mm to the next robot, mm/s^2 (rolling braking that the league measured on this carpet: 0.32 m/s^2)


def one(q, t):
    p0, u, a = q[:2], q[2:4], q[4]; v = np.hypot(*u) + 1e-9; s = np.minimum(t, v / max(a, 1e-9)); return p0 + np.outer(s, u) - 0.5 * a * np.outer(s ** 2, u / v)


def two(q, t):
    p0, u, A, ts = q[:2], q[2:4], q[4:6], q[6]; s = np.minimum(t, ts); w = u - A * ts; v = np.hypot(*w) + 1e-9; r = np.clip(t - ts, 0, v / A_ROLL)
    return p0 + np.outer(s, u) - 0.5 * np.outer(s ** 2, A) + np.outer(r, w) - 0.5 * A_ROLL * np.outer(r ** 2, w / v)


def fit(f, starts, lo, hi, t, P, scale):
    best = min((least_squares(lambda q: (f(q, t) - P).ravel(), np.clip(q0, lo, hi), bounds=(lo, hi), x_scale=scale, loss="soft_l1", f_scale=4.0) for q0 in starts), key=lambda s: s.cost)
    e = (f(best.x, t) - P).ravel(); return best.x, np.sqrt((e ** 2).sum() / max(len(e) - len(lo), 1)), e


def main(src, dst):
    z = np.load(src); info = dict(eval(s) for s in z["info"]); B, R, K = z["balls"], z["robots"], z["tball"]; L, W = info["length"] / 2, info["width"] / 2; K = K[K[:, 1] == 0]; K = K[np.argsort(K[:, 0])]
    walls = [(0, 1, L + info["boundary_goal_line"]), (0, -1, L + info["boundary_goal_line"]), (1, 1, W + info["boundary"]), (1, -1, W + info["boundary"])]; name = ["x+", "x-", "y+", "y-"]; rows, path = [], []; R = R[np.argsort(R[:, 0], kind="stable")]
    for c in np.unique(B[:, 1]):
        b = B[B[:, 1] == c]; b = b[np.argsort(b[:, 0], kind="stable")]; dt = np.median(np.diff(np.unique(b[:, 0])))
        for r in tracks(b):
            t, P = b[r, 0], b[r, 2:4]
            for w, (ax, sg, pos) in enumerate(walls):
                s = sg * P[:, ax]; m = np.flatnonzero(s > pos - 200)
                if len(m) == 0: continue
                for g in np.split(m, np.flatnonzero(np.diff(m) > 1) + 1):
                    k = g[np.argmax(s[g])]; lo, hi = np.searchsorted(t, [t[k] - 0.3, t[k] + 0.3]); hi = min(hi, len(t))
                    if s[k] - s[lo:k + 1].min() < 40 or s[k] - s[k:hi].min() < 40: continue
                    q = np.c_[pos - 21.5 - s, P[:, 1 - ax]]                                                                                      # n, l
                    i0, i1 = np.searchsorted(t, [t[k] - BEFORE - 1e-3, t[k] + AFTER + 1e-3]); pre, post = np.arange(i0, k), np.arange(k + 1, i1)
                    seen0, seen1 = len(pre) * dt / BEFORE, len(post) * dt / AFTER; x = dict(cam=c, wall=w, t=t[k], along=P[k, 1 - ax], stop=s[k], seen_before=seen0, seen_after=seen1)
                    rr = R[np.searchsorted(R[:, 0], t[k] - BEFORE):np.searchsorted(R[:, 0], t[k] + AFTER)]
                    d = np.hypot(np.interp(rr[:, 0], t, P[:, 0]) - rr[:, 2], np.interp(rr[:, 0], t, P[:, 1]) - rr[:, 3]) if len(rr) else np.array([9e9]); x["robot"] = d.min()
                    kk = K[np.searchsorted(K[:, 0], t[k] - BEFORE):np.searchsorted(K[:, 0], t[k] - 0.02)]; x["height"] = 1000 * kk[:, 4].max() if len(kk) else np.nan
                    if len(pre) >= 6 and len(post) >= 12:
                        a = np.polyfit(t[pre] - t[k], q[pre], 2 if len(pre) >= 12 else 1); v_in = a[-2]; T = t[post] - t[k]; Q = q[post]     # speed at the contact from the way before
                        x["vn"], x["vl"] = v_in; x["a_before"] = 2 * a[0] @ v_in / np.hypot(*v_in) if len(a) == 3 else np.nan; x["noise"] = np.sqrt(((np.polynomial.polynomial.polyval(t[pre] - t[k], a[::-1]).T - q[pre]) ** 2).mean())
                        u = (Q[4] - Q[0]) / (T[4] - T[0]); big = 20000.0; V = np.array([50, 50, 500, 500, 500.0])
                        q1, r1, _ = fit(one, [np.r_[Q[0] - u * T[0], u, 300.0]], [-big] * 4 + [0], [big] * 4 + [9000], T, Q, V)
                        S = [np.r_[Q[0] - u * T[0], u, A, 0.0, ts] for A in (1500.0, 4000.0) for ts in (0.08, 0.2, 0.35)]
                        q2, r2, _ = fit(two, S, [-big] * 4 + [-9000] * 2 + [0.01], [big] * 4 + [9000] * 2 + [AFTER], T, Q, np.r_[50, 50, 500, 500, 2000, 2000, 0.1])
                        end = q2[2:4] - q2[4:6] * q2[6]; x |= dict(rms1=r1, rms2=r2, out_n=q2[2], out_l=q2[3], brake_n=q2[4], brake_l=q2[5], slide=q2[6], roll_n=end[0], roll_l=end[1])
                    rows.append(x); path.append(np.c_[np.full(i1 - i0, len(rows) - 1), t[i0:i1] - t[k], q[i0:i1]])
    keys = ["cam", "wall", "t", "along", "stop", "seen_before", "seen_after", "robot", "height", "vn", "vl", "a_before", "noise", "rms1", "rms2", "out_n", "out_l", "brake_n", "brake_l", "slide", "roll_n", "roll_l"]
    M = np.array([[x.get(k, np.nan) for k in keys] for x in rows]); np.savez(dst, M=M, keys=np.array(keys), path=np.concatenate(path), names=np.array(name)); D = {k: M[:, i] for i, k in enumerate(keys)}
    goal = (D["wall"] < 2) & (np.abs(D["along"]) < info["goal_width"] / 2 + 100); ok = {"all turning points near a wall": np.ones(len(M), bool), "not at a goal": ~goal, "seen before and after (80 %)": (D["seen_before"] > .8) & (D["seen_after"] > .8),
        "no robot within 20 cm": D["robot"] > NEAR, "not flying (below 4 cm)": ~(D["height"] > 40), "speed towards the wall above 0.3 m/s": -D["vn"] > 300,
        "rolls freely before the hit": (D["a_before"] > -1000) & (D["a_before"] < 400)}                      # mm/s^2 along the way; a rolling ball on this carpet: -320
    a = np.ones(len(M), bool)
    for k, v in ok.items(): a &= v; print(f"   {k:42s} {v.sum():4d}   left {a.sum():4d}")
    print("wall cam   t[s]  along  stop  robot  z  | speed in n,l | out n,l | braking n,l  time | rolls n,l | error one, two step [mm]"); t0 = B[0, 0]
    for x in M[a][np.argsort(M[a][:, 2])]:
        y = dict(zip(keys, x)); print(f"  {name[int(y['wall'])]}  {y['cam']:.0f} {y['t'] - t0:7.1f} {y['along']:6.0f} {y['stop']:5.0f} {min(y['robot'], 9999):5.0f} {y['height']:4.0f} | {y['vn']:6.0f} {y['vl']:6.0f} | {y['out_n']:5.0f} {y['out_l']:6.0f} | {y['brake_n']:5.0f} {y['brake_l']:5.0f} {y['slide']:.2f} | {y['roll_n']:5.0f} {y['roll_l']:6.0f} | {y['rms1']:5.1f} {y['rms2']:5.1f}   before {y['noise']:.1f}")


if __name__ == "__main__": main(*sys.argv[1:3])
