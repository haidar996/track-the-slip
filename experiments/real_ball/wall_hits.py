"""Find wall hits of the real ball in the extracted camera data (one RoboCup match).
A hit = the ball rolls towards a wall, turns within one or two pictures next to the wall and rolls back. Units: mm, s.
Run with: python3 -I wall_hits.py match1.npz hits1.npz"""
import sys; sys.path.insert(0, "/home/haidar/.local/lib/python3.10/site-packages")
import numpy as np
BEFORE, AFTER = 0.25, 0.60                                                                    # s, the time window we want to see around a hit


def tracks(b, gap=0.075):
    """Link the detections of one camera to tracks. b: rows (t, camera, x, y, confidence, area, frame), sorted by time."""
    out, act = [], []                                                                         # active track: [t, x, y, vx, vy, list of rows]
    t = b[:, 0]; start = np.r_[0, np.flatnonzero(np.diff(t) > 1e-6) + 1, len(b)]
    for i, j in zip(start[:-1], start[1:]):
        now = t[i]; keep = []
        for a in act: (keep if now - a[0] <= gap else out).append(a)
        act = keep; used = set()
        for k in range(i, j):
            x, y = b[k, 2], b[k, 3]; best, bd = None, 1e9
            for a in act:
                if id(a) in used: continue
                dt = now - a[0]; v = np.hypot(a[3], a[4]); d = min(np.hypot(x - a[1] - a[3] * dt, y - a[2] - a[4] * dt), np.hypot(x - a[1], y - a[2]))
                if d < 40 + 1.3 * v * dt + (110 if len(a[5]) < 3 else 0) and d < bd: best, bd = a, d
            if best is None: act.append([now, x, y, 0.0, 0.0, [k]]); used.add(id(act[-1])); continue
            r = best[5]; r.append(k); used.add(id(best)); q = r[-3:]; dt = b[q[-1], 0] - b[q[0], 0]
            best[:5] = [now, x, y, (b[q[-1], 2] - b[q[0], 2]) / dt, (b[q[-1], 3] - b[q[0], 3]) / dt]
    return [np.array(a[5]) for a in out + act if len(a[5]) >= 12]


def main(src, dst):
    z = np.load(src); info = dict(eval(s) for s in z["info"]); B, R, K = z["balls"], z["robots"], z["tball"]; L, W = info["length"] / 2, info["width"] / 2
    walls = {"x+": (0, 1, L + info["boundary_goal_line"]), "x-": (0, -1, L + info["boundary_goal_line"]), "y+": (1, 1, W + info["boundary"]), "y-": (1, -1, W + info["boundary"])}
    print("walls expected at x = ±%.0f, y = ±%.0f mm" % (walls["x+"][2], walls["y+"][2])); H = []
    for c in np.unique(B[:, 1]):
        b = B[(B[:, 1] == c)]; b = b[np.argsort(b[:, 0], kind="stable")]; T = tracks(b); n = 0
        for r in T:
            t, P = b[r, 0], b[r, 2:4]
            for w, (ax, sg, pos) in walls.items():
                s = sg * P[:, ax]; m = np.flatnonzero(s > pos - 200)
                if len(m) == 0: continue
                for g in np.split(m, np.flatnonzero(np.diff(m) > 1) + 1):                     # one visit of the strip next to the wall
                    k = g[np.argmax(s[g])]; lo, hi = np.searchsorted(t, [t[k] - 0.3, t[k] + 0.3]); hi = min(hi, len(t))
                    if s[k] - s[lo:k + 1].min() < 40 or s[k] - s[k:hi].min() < 40: continue   # must come from the field and go back
                    H.append((c, list(walls).index(w), t[k], s[k], P[k, 1 - ax], t[k] - t[0], t[-1] - t[k])); n += 1
        print(f"camera {c:.0f}: {len(b)} detections, {len(T)} tracks, {n} turning points near a wall")
    H = np.array(H); np.savez(dst, H=H, walls=np.array(list(walls)))
    for i, w in enumerate(walls):
        h = H[H[:, 1] == i]; print(f"wall {w}: {len(h)} turning points; distance of the ball centre from the middle, sorted:", np.sort(h[:, 3]).round().astype(int).tolist()[-60:])
    print("clock of the trackers minus clock of the pictures, first and last [s]:", round(K[0, 0] - B[0, 0], 3), round(K[-1, 0] - B[-1, 0], 3))


if __name__ == "__main__": main(*sys.argv[1:3])
