"""Is the uncertainty of the filter honest?  NIS = surprise of every picture (should be 2 on average, 95 % below 5.99), NEES = the same for the 0.5 s forecast against the truth.
One common scale c for all noise numbers: measured on set B (development launches), then checked on C.  Usage: nis.py FILTER COND"""
import sys, json, math, ctypes, time
import numpy as np
f, cond = sys.argv[1:3]; sys.argv = sys.argv[:1]; sys.path[:0] = [".", "experiments"]
import step_10b_learn as L
K = L.K; d = ctypes.c_double; p = K._p; t0 = time.time(); slip = f.startswith("slip"); ids = (L.SPLIT["val"] + L.SPLIT["test"])[::2]
num = min((json.load(open(f"outputs/step3/B_{cond}/{f}_s{j}.json")) for j in range(3)), key=lambda r: r["train_error"])["numbers"]
VAR = ("q", "q_w", "q_mu"); STD = ("sigma", "sig_b", "sig_w", "s0", "s_l")                                     # variances and standard deviations: all noise numbers of the filter
scaled = lambda c: {k: v * c if k in VAR else v * math.sqrt(c) if k in STD else v for k, v in num.items()}
def run(s, th, noise=None):
    nis, nees, err, sig = [], [], [], []
    for i in ids:
        raw = np.load(f"outputs/{L.SETS[s]}/launch_{i:04d}.npz"); r = L.apply_condition(L.CAM, raw, L.CONDITIONS[cond], 1000 + i); T, X, V = raw["t_phys"].astype(float), raw["pos"][:, :2].astype(float), raw["vel"][:, :2].astype(float)
        F = K.SlipKF(th, slip); R = th["sigma"] ** 2; tc, ok, xy = r["t_capture"], r["valid"], r["xy"]; lag = float(np.median(r["t_arrive"] - tc)) if "t_arrive" in r else 0.0; first = None
        for k in range(len(tc)):
            if ok[k] and F._on:                                                                                # the prediction for this picture, before the picture is used
                S, C = F._S.copy(), F._P.copy(); n = max(1, math.ceil((tc[k] - F.t) / 0.02 - 1e-9))
                for _ in range(n): K._core.slipkf_frame(p(S), p(C), d((tc[k] - F.t) / n), p(np.zeros(2)), 0, p(F.th), p(F.geo), F.slip, 1)
                y = xy[k] - S[:2]
                if first is not None and tc[k] - first > 0.1 and math.hypot(*(np.interp(tc[k], T, V[:, j]) for j in (0, 1))) > 0.05: nis.append(y @ np.linalg.solve(C[:2, :2] + R * np.eye(2), y))
            F.update(float(tc[k]), xy[k] if ok[k] else None, bool(ok[k])); first = tc[k] if first is None and ok[k] else first
            if k % 12 or first is None or tc[k] - first < 0.1 or not F._on or tc[k] + 0.5 > T[-1] or math.hypot(*(np.interp(tc[k], T, V[:, j]) for j in (0, 1))) < 0.05: continue
            S, C = F._S.copy(), F._P.copy()
            for _ in range(50): K._core.slipkf_frame(p(S), p(C), d(0.01), p(np.zeros(2)), 0, p(F.th), p(F.geo), F.slip, 1)
            e = S[:2] - np.array([np.interp(tc[k] + 0.5, T, X[:, j]) for j in (0, 1)]); nees.append(e @ np.linalg.solve(C[:2, :2], e)); err.append(e @ e); sig.append(np.trace(C[:2, :2]))
    return np.array(nis), np.array(nees), np.array(err), np.array(sig)
show = lambda n, r: print(f"   {n:26s} NIS mean {r[0].mean():6.2f}, below 5.99: {100 * (r[0] < 5.991).mean():5.1f} % | 0.5 s forecast: NEES mean {r[1].mean():7.2f}, median {np.median(r[1]):5.2f}, below 5.99: {100 * (r[1] < 5.991).mean():5.1f} % | RMS error {1000 * math.sqrt(r[2].mean()):.1f} mm, the filter expects {1000 * math.sqrt(r[3].mean()):.1f} mm")
print(f"{f}, {cond}: sigma = {1000 * num['sigma']:.1f} mm ({len(ids)} launches per set)"); a = run("B", num); c = a[0].mean() / 2; show("B, numbers as learned", a); q = scaled(c); b = run("B", q); show(f"B, all noise x {c:.3f}", b); print(f"   common scale: sigma would be {1000 * q['sigma']:.1f} mm"); x, y = run("C", num), run("C", q); show("C, numbers as learned", x); show("C, scale measured on B", y)
print(f"   does the scale change the forecast? C: RMS {1000 * math.sqrt(x[2].mean()):.2f} -> {1000 * math.sqrt(y[2].mean()):.2f} mm   ({time.time() - t0:.0f} s)")
