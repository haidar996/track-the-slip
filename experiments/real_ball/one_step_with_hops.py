"""Fair test: can the simple law 'rolls at once' explain the real hits when it may hop, too? Error on unseen pictures (fit on every second picture)."""
import sys, os; sys.path.insert(0, "/home/haidar/.local/lib/python3.10/site-packages"); sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hop_fit.py")).read().split("good = np.flatnonzero")[0])                          # only the definitions of hop_fit.py
i = int(sys.argv[3]); good = np.flatnonzero((D["seen_before"] > .8) & (D["seen_after"] > .8) & (D["robot"] > 200) & (-D["vn"] > 600) & (D["a_before"] > -1000) & (D["a_before"] < 400)); i = good[np.argsort(D["t"][good])][i]
p = path[path[:, 0] == i]; b = p[:, 1] > 1e-6; T, Q = p[b, 1], p[b, 2:4]; u = (Q[4] - Q[0]) / (T[4] - T[0]); ax, sg, pos = walls[int(D["wall"][i])]; C = CAM[int(D["cam"][i])]; H = hop(np.array([pos - 21.5 - sg * C[ax], C[1 - ax], C[2]], float)); vin = -D["vn"][i]


def one_hop(q, t):                                                                            # q: place (2), speed (2), braking along the way, hop speed, share kept: braking never changes
    w = q[2:4] / (np.hypot(*q[2:4]) + 1e-9); return H(np.r_[q[:4], q[4] * w, AFTER, q[5:7]], t)


V = (0.05 * vin, 0.32 * vin); p0 = Q[0] - u * T[0]; M1 = ("rolls at once + hops", one_hop, [np.r_[p0, u, a, v, 0.5] for a in (300.0, 1500.0) for v in V], [-big] * 4 + [0, 0, 0], [big] * 4 + [9000, 2500, 0.9], np.r_[50, 50, 500, 500, 500, 300, 0.3])
M2 = ("slides, then rolls + hops", H, [np.r_[p0, u, 2500.0, 0.0, ts, v, 0.5] for ts in (0.15,) for v in V], [-big] * 4 + [-9000] * 2 + [0.01, 0, 0], [big] * 4 + [9000] * 2 + [AFTER, 2500, 0.9], np.r_[50, 50, 500, 500, 2000, 2000, 0.1, 300, 0.3]); out = []
for n, f, s, lo, hi, sc in (M1, M2):
    cv = np.sqrt(np.mean([((f(fit(f, s, lo, hi, T[k::2], Q[k::2], sc)[0], T[1 - k::2]) - Q[1 - k::2]) ** 2).mean() for k in (0, 1)])); q = fit(f, s, lo, hi, T, Q, sc)[0]; out.append(f"{n} {cv:5.2f} mm" + (f" (constant braking {q[4] / 1000:.2f} m/s2)" if len(q) == 7 else ""))
print(f"{vin / 1000:.2f} m/s, camera {D['cam'][i]:.0f}:  " + "   |   ".join(out))
