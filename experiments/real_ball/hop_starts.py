"""Is the hop speed a result or only the start value of the fit? Same fit from four other start values; also the table of speeds for a chart."""
import sys, io, contextlib, os; sys.path.insert(0, "/home/haidar/.local/lib/python3.10/site-packages"); sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hop_fit.py")).read().split("good = np.flatnonzero")[0]; exec(src)                      # only the definitions of hop_fit.py
only = float(sys.argv[3]); i = int(np.argmin(np.abs(D["t"] - D["t"].min() - only) + 1e3 * (D["cam"] != 0))); p = path[path[:, 0] == i]; b = p[:, 1] > 1e-6; T, Q = p[b, 1], p[b, 2:4]
u = (Q[4] - Q[0]) / (T[4] - T[0]); ax, sg, pos = walls[int(D["wall"][i])]; C = CAM[int(D["cam"][i])]; H = hop(np.array([pos - 21.5 - sg * C[ax], C[1 - ax], C[2]], float)); vin = -D["vn"][i]; lo, hi, sc = [-big] * 4 + [-9000] * 2 + [0.01], [big] * 4 + [9000] * 2 + [AFTER], np.r_[50, 50, 500, 500, 2000, 2000, 0.1]
print(f"hit at speed {vin / 1000:.2f} m/s, camera {D['cam'][i]:.0f}: fitted hop speed / speed in, error [mm]")
for s in (0.0, 0.15, 0.45, 0.6):
    q, e, _ = fit(H, [np.r_[Q[0] - u * T[0], u, 3000.0, 0.0, 0.2, s * vin, 0.5]], lo + [0, 0], hi + [2500, 0.9], T, Q, np.r_[sc, 300, 0.3]); w = q[2:4] - q[4:6] * q[6]; print(f"   start {s:.2f} -> {q[7] / vin:.2f}   error {e:.2f}   right after {q[2] / vin:.2f}, rolling {w[0] / vin:.2f}")
S = lambda t, x, w=5: [(round(t[j:j + w].mean(), 3), round(np.polyfit(t[j:j + w], x[j:j + w], 1)[0] / 1000, 3)) for j in range(0, len(t) - w + 1, 2)]
print("   time, speed away from the wall:", S(T, Q[:, 0]))
