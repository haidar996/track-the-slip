"""All saved wall hits of real balls: which are clean, how much speed is lost before the ball rolls again, and which motion law fits better?
Input: files of read_matches.py. The rules were fixed before the matches were read (RESUME.md, 2026-12-25 00:59).
  rolls at once      : place, speed, constant braking along the way (5 numbers) + hops (2 numbers)
  slides, then rolls : place, speed, braking vector while sliding, sliding time (7 numbers) + hops (2 numbers); while rolling it brakes as the league measured on this carpet
Error = on unseen pictures (fit on every second picture, error on the others, both ways).
Run with: python3 -I -B all_hits.py OUT.npz FILE.npz [FILE.npz ...]"""
import sys, os, json, ast, time, ctypes; sys.path.insert(0, "/home/haidar/.local/lib/python3.10/site-packages"); sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from wall_hits import tracks
from read_matches import walls_of
G, BEFORE, AFTER, BIG = 9810.0, 0.25, 0.50, 2e4; HOP = (0.05, 0.32)                                                           # start values for the hop speed / speed before the wall


LIB = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../outputs/real_ball/law.so")); PD = ctypes.POINTER(ctypes.c_double)     # built with: gcc -O2 -shared -fPIC -o outputs/real_ball/law.so experiments/real_ball/law.c -lm
LIB.law.argtypes = [PD, ctypes.c_int, PD, ctypes.c_int, PD, ctypes.c_double, PD]; LIB.law.restype = None; ptr = lambda x: x.ctypes.data_as(PD)


def law(q, t, cam, a_roll):
    """The same as law_numpy (checked), about 50 times faster."""
    q, t = np.ascontiguousarray(q, float), np.ascontiguousarray(t, float); out = np.empty((len(q), len(t), 2)); c = None if cam is None else np.ascontiguousarray(cam, float); LIB.law(ptr(q), len(q), ptr(t), len(t), None if c is None else ptr(c), float(a_roll), ptr(out)); return out


def law_numpy(q, t, cam, a_roll):
    """q: (m, 9) = place 2, speed 2, braking 2, sliding time, hop speed, share of the hop speed that is left after a landing. Returns the places seen by the camera, (m, n, 2). cam None: no camera effect."""
    t = np.asarray(t)[None, :, None]; p, u, A, ts, vz, ef = q[:, None, :2], q[:, None, 2:4], q[:, None, 4:6], q[:, None, 6:7], q[:, None, 7:8].copy(), q[:, None, 8:9]
    w = u - A * ts; sp = np.sqrt((w ** 2).sum(-1, keepdims=True)) + 1e-9; w = w / sp; rm = sp / a_roll
    V = lambda c: u - A * np.minimum(c, ts) - a_roll * w * np.clip(c - ts, 0, rm)                                             # speed after the braking time c
    def way(c): s, r = np.minimum(c, ts), np.maximum(c - ts, 0); rr = np.minimum(r, rm); return u * c - A * (0.5 * s ** 2 + ts * r) - a_roll * w * (0.5 * rr ** 2 + rm * (r - rr))
    x, h, a, base = np.zeros((len(q), t.shape[1], 2)), np.zeros((len(q), t.shape[1], 1)), np.zeros((len(q), 1, 1)), p.copy()
    for _ in range(6):                                                                                                       # in the air: no braking; at the landing the braking of the flight comes at once
        T = np.where(2 * vz / G > 0.004, 2 * vz / G, 0.0); v, d = V(a), t - a; s = (d >= 0) & (d < T); x = np.where(s, base + v * d, x); h = np.where(s, vz * d - 0.5 * G * d ** 2, h); base = base + v * T; a = a + T; vz = vz * ef * (T > 0)
    x = np.where(t >= a, base + way(t) - way(a), x); return x if cam is None else x + (x - cam[:2]) * h / (cam[2] - h)


def simple(q):                                                                                                                # rolls at once: braking along the way for the whole time
    w = q[:, 2:4] / (np.hypot(q[:, 2], q[:, 3])[:, None] + 1e-9); return np.c_[q[:, :4], q[:, 4:5] * w, np.full(len(q), 9.0), q[:, 5:7]]


def solve_all(f, S, lo, hi, sc, t, P, masks, steps=60):
    """Levenberg-Marquardt for all start values and all masks (which pictures count) at the same time; soft-L1 loss with 4 mm. Returns the best numbers for every mask."""
    S = np.clip(np.array(S), lo + 1e-6 * sc, hi - 1e-6 * sc); K, n = len(masks), len(S); q = np.tile(S, (K, 1)); m = np.repeat(np.array(masks, float), n, 0)[:, :, None]; p = q.shape[1]; lam = np.full(len(q), 1e-2)
    def cost(Y): z = ((Y - P) / 4) ** 2 * m; return (np.sqrt(1 + z) - 1).sum((1, 2)), z
    Y = f(q, t); c, z = cost(Y); calm = 0
    for _ in range(steps):
        d = np.where(q + 1e-5 * sc > hi, -1e-5, 1e-5) * sc; Q = (q[:, None] + d[:, :, None] * np.eye(p)[None]).reshape(-1, p); J = ((f(Q, t).reshape(len(q), p, *P.shape) - Y[:, None]) / d[:, :, None, None] * sc[None, :, None, None] * m[:, None]).reshape(len(q), p, -1)
        w = (1 / np.sqrt(1 + z) * m).reshape(len(q), 1, -1); g = (J * w * (Y - P).reshape(len(q), 1, -1)).sum(-1); H = np.einsum("aik,ajk->aij", J * w, J); fix = ((q <= lo + 1e-9 * sc) & (g > 0)) | ((q >= hi - 1e-9 * sc) & (g < 0))
        H = np.where(fix[:, :, None] | fix[:, None], 0.0, H); g = np.where(fix, 0.0, g); dg = np.einsum("aii->ai", H); H = H + np.einsum("ai,ij->aij", lam[:, None] * dg + 1e-6 * dg.max(1, keepdims=True) + 1e-9, np.eye(p))
        qn = np.clip(q - np.linalg.solve(H, g[:, :, None])[:, :, 0] * sc, lo, hi); Yn = f(qn, t); cn, zn = cost(Yn); ok = cn < c; calm = calm + 1 if ((c - cn)[ok] < 1e-5 * c[ok] + 1e-9).all() else 0
        q, Y, z, c, lam = np.where(ok[:, None], qn, q), np.where(ok[:, None, None], Yn, Y), np.where(ok[:, None, None], zn, z), np.where(ok, cn, c), np.where(ok, lam / 3, np.minimum(lam * 4, 1e8))
        if calm >= 6: break
    c = c.reshape(K, n); return [q[k * n + c[k].argmin()] for k in range(K)]


def fit(kind, t, P, vin, cam, a_roll, hops=True):
    u = np.polyfit(t[:5], P[:5], 1)[0]; p = P[0] - u * t[0]; H = tuple(h * vin for h in HOP) if hops else (0.0,); hv = 2500.0 if hops else 1e-6
    if kind == 1: S = [np.r_[p, u, a, v, 0.5] for a in (300.0, 1500.0) for v in H]; lo, hi, sc = np.r_[[-BIG] * 4, 0, 0, 0], np.r_[[BIG] * 4, 9000, hv, 0.9], np.r_[50, 50, 500, 500, 500, 300, 0.3]; f = lambda Q, T: law(simple(Q), T, cam, a_roll)
    else: S = [np.r_[p, u, 2500.0, 0.0, ts, v, 0.5] for ts in (0.08, 0.2, 0.35) for v in H]; lo, hi, sc = np.r_[[-BIG] * 4, [-9000] * 2, 0.01, 0, 0], np.r_[[BIG] * 4, [9000] * 2, AFTER, hv, 0.9], np.r_[50, 50, 500, 500, 2000, 2000, 0.1, 300, 0.3]; f = lambda Q, T: law(Q, T, cam, a_roll)
    even = np.arange(len(t)) % 2 == 0; q0, q1, q = solve_all(f, S, lo, hi, sc, t, P, [even, ~even, np.ones(len(t), bool)]); Y = f(np.array([q0, q1]), t)
    return np.sqrt((((Y[0] - P)[~even] ** 2).mean() + ((Y[1] - P)[even] ** 2).mean()) / 2), q


KEYS = ["match", "event", "cam", "wall", "time", "along", "stop", "seen_before", "seen_after", "robot", "height", "vn", "vl", "a_before", "noise", "goal", "clean", "useful", "e1", "e2", "e1_nohop", "e2_nohop", "out", "roll", "out_nohop", "roll_nohop", "hop", "slide", "early", "late", "a1"]


def views(file, number):
    z = np.load(file); info = json.loads(str(z["info"])); W = walls_of(info); CAM = ast.literal_eval(info["camera_xyz_and_pixels"]); rb = info["ball_radius"] or 21.5; ids = ast.literal_eval(info["trackers"]); src = next((v[0] for s, v in ids.items() if "TIGERs" in s), 0)
    a_roll = 1000 * -info.get("acc_roll", -0.32) or 320.0; out, path = [], []; B, R, K, E = z["balls"], z["robots"], z["tball"], z["events"]
    for e, th, w, c, *_ in E:
        ax, sg, line, wall = W[int(w)]; b = B[(B[:, 0] == e) & (B[:, 2] == c)][:, 1:]; dt = np.median(np.diff(np.unique(b[:, 0])))
        r = next((r for r in tracks(b) if np.abs(b[r, 0] - th).min() < 1e-6), None)
        if r is None: continue
        t, P = b[r, 0], b[r, 2:4]; s = sg * P[:, ax]; j = np.flatnonzero((t > th - 0.03) & (t < th + 0.1)); k = j[np.argmax(s[j])]; q = np.c_[wall - rb - s, P[:, 1 - ax]]
        pre, post = np.flatnonzero((t >= t[k] - BEFORE - 1e-3) & (np.arange(len(t)) < k)), np.flatnonzero((t <= t[k] + AFTER + 1e-3) & (np.arange(len(t)) > k)); x = dict(match=number, event=e, cam=c, wall=w, time=t[k] - info["t_start"], along=P[k, 1 - ax], stop=s[k] - (wall - rb))
        x["seen_before"], x["seen_after"] = len(pre) * dt / BEFORE, len(post) * dt / AFTER; rr = R[(R[:, 0] == e) & (R[:, 1] > t[k] - BEFORE) & (R[:, 1] < t[k] + AFTER)][:, 1:]
        x["robot"] = np.hypot(np.interp(rr[:, 0], t, P[:, 0]) - rr[:, 2], np.interp(rr[:, 0], t, P[:, 1]) - rr[:, 3]).min() if len(rr) else 9999.0
        kk = K[(K[:, 0] == e) & (K[:, 2] == src) & (K[:, 1] > t[k] - BEFORE) & (K[:, 1] < t[k] - 0.02)]; x["height"] = 1000 * kk[:, 5].max() if len(kk) else 0.0; x["goal"] = w < 2 and abs(x["along"]) < info["goal_width"] / 2 + 100
        if len(pre) >= 12:
            a = np.polyfit(t[pre] - t[k], q[pre], 2); x["vn"], x["vl"] = -a[1, 0], a[1, 1]; x["a_before"] = 2 * a[0] @ a[1] / np.hypot(*a[1]); x["noise"] = np.sqrt(((np.stack([np.polyval(a[:, i], t[pre] - t[k]) for i in (0, 1)], 1) - q[pre]) ** 2).mean())
        x["clean"] = x["seen_before"] > .8 and x["seen_after"] > .8 and x["robot"] > 200 and x["height"] < 40 and x.get("vn", 0) > 300 and -1000 < x["a_before"] < 400 and not x["goal"] and abs(x["stop"]) < 100; x["useful"] = x["clean"] and x["vn"] >= 600
        if x["useful"]:
            i, o = np.polyfit(t[pre[-5:]] - t[k], q[pre[-5:], 0], 1), np.polyfit(t[post[:3]] - t[k], q[post[:3], 0], 1); tc = np.clip((o[1] - i[1]) / (i[0] - o[0]), t[k - 1] - t[k], t[post[0]] - t[k] - 1e-3) if abs(i[0] - o[0]) > 50 else 0.0
            T, Q = t[post] - t[k] - tc, q[post]; C = CAM[int(c)]; cam = np.array([wall - rb - sg * C[ax], C[1 - ax], C[2] - rb], float)
            for h, tag in ((True, ""), (False, "_nohop")):
                x["e1" + tag], q1 = fit(1, T, Q, x["vn"], cam, a_roll, h); x["e2" + tag], q2 = fit(2, T, Q, x["vn"], cam, a_roll, h); x["out" + tag], x["roll" + tag] = q2[2] / x["vn"], (q2[2] - q2[4] * q2[6]) / x["vn"]
                if h: x["hop"], x["slide"], x["a1"] = q2[7] / x["vn"], q2[6], q1[4]
            m1, m2 = T <= 0.10, T >= 0.35; x["early"], x["late"] = np.polyfit(T[m1], Q[m1, 0], 1)[0] / x["vn"], np.polyfit(T[m2], Q[m2, 0], 1)[0] / x["vn"]
            path.append(np.c_[np.full(len(t), number), np.full(len(t), e), np.full(len(t), c), t - t[k] - tc, q])
        out.append([float(x.get(k, np.nan)) for k in KEYS])
    return np.array(out).reshape(-1, len(KEYS)), path, info


if __name__ == "__main__":
    t0 = time.time(); M, path = [], []
    for i, f in enumerate(sys.argv[2:]): m, p, info = views(f, i); M.append(m); path += p
    M = np.concatenate(M); D = {k: M[:, i] for i, k in enumerate(KEYS)}; np.savez(sys.argv[1], M=M, keys=np.array(KEYS), path=np.concatenate(path) if path else np.zeros((0, 6)), files=np.array([os.path.basename(f) for f in sys.argv[2:]])); one = lambda s: len({(a, b) for a, b in zip(D["match"][s], D["event"][s])})
    print(f"{len(sys.argv) - 2} matches: {one(D['match'] >= 0)} arrivals, {one(D['clean'] == 1)} clean, {one(D['useful'] == 1)} useful   ({time.time() - t0:.0f} s)")
    if len(sys.argv) < 5:
        for m in M[D["useful"] == 1]: y = dict(zip(KEYS, m)); print(f"   t {y['time']:7.1f}  camera {y['cam']:.0f}  {y['vn'] / 1000:.2f} m/s | errors with hops {y['e1']:5.2f} {y['e2']:5.2f}, without {y['e1_nohop']:5.2f} {y['e2_nohop']:5.2f} | right after {y['out']:.2f}, rolling {y['roll']:.2f}, lost {1 - y['roll'] / y['out']:.0%} (without hops {1 - y['roll_nohop'] / y['out_nohop']:.0%}), hop {y['hop']:.2f} | first 0.1 s {y['early']:.2f}, 0.35 to 0.5 s {y['late']:.2f}")
