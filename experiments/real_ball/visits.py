"""What happens to every ball that comes within 20 cm of a wall? Uses all detections (not only long tracks)."""
import sys, os; sys.path.insert(0, "/home/haidar/.local/lib/python3.10/site-packages"); sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
z = np.load(sys.argv[1]); info = dict(eval(s) for s in z["info"]); B, R, K = z["balls"], z["robots"], z["tball"]; L, W = info["length"] / 2, info["width"] / 2; t0 = B[:, 0].min()
walls = {"x+": (2, 1, L + info["boundary_goal_line"]), "x-": (2, -1, L + info["boundary_goal_line"]), "y+": (3, 1, W + info["boundary"]), "y-": (3, -1, W + info["boundary"])}
print("ball positions, lowest and highest 0.1 %: x", np.percentile(B[:, 2], [.1, 99.9]).round(), "y", np.percentile(B[:, 3], [.1, 99.9]).round())
edges = np.arange(-7000, 7001, 1000); print("detections per metre in x:", dict(zip(edges[:-1].tolist(), np.histogram(B[:, 2], edges)[0].tolist())))
for w, (ax, sg, pos) in walls.items():
    s = sg * B[:, ax]; near = B[(s > pos - 200) & (s < pos + 400)]; near = near[np.argsort(near[:, 0])]
    if len(near) == 0: print(f"wall {w}: the ball never came within 20 cm"); continue
    V = np.split(near, np.flatnonzero(np.diff(near[:, 0]) > 0.5) + 1); print(f"wall {w}: {len(V)} visits")
    for v in V:
        a, e = v[0, 0], v[-1, 0]; c = np.bincount(v[:, 1].astype(int)).argmax(); b = B[(B[:, 1] == c) & (B[:, 0] > a - 0.4) & (B[:, 0] < e + 0.6)]; b = b[np.argsort(b[:, 0])]
        pre = b[(b[:, 0] < a) & (b[:, 0] > a - 0.15)]; post = b[(b[:, 0] > e) & (b[:, 0] < e + 0.15)]; sp = lambda q: np.polyfit(q[:, 0] - a, sg * q[:, ax], 1)[0] / 1000 if len(q) > 3 else np.nan
        rr = R[(R[:, 0] > a - 0.1) & (R[:, 0] < e + 0.3)]; d = np.hypot(np.interp(rr[:, 0], b[:, 0], b[:, 2]) - rr[:, 2], np.interp(rr[:, 0], b[:, 0], b[:, 3]) - rr[:, 3]).min() if len(rr) else np.nan
        kk = K[(K[:, 1] == 0) & (K[:, 0] > a - 0.3) & (K[:, 0] < a)]; h = 1000 * kk[:, 4].max() if len(kk) else np.nan
        print(f"   t {a - t0:7.1f} s  stays {e - a:6.2f} s, {len(v):5d} positions, furthest {(sg * v[:, ax]).max():5.0f} of {pos}, speed in {sp(pre):5.2f} and after leaving {sp(post):5.2f} m/s, next robot {d:5.0f} mm, height before {h:4.0f} mm, along {np.median(v[:, 5 - ax]):6.0f}")
