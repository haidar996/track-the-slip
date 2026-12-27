#!/usr/bin/env python3
"""Step 4, code checks of immkf.py (the opponents of the slip filter).  Only training launches of physics B; nothing is learned.
  limit      with p0 = p_b = r_s = 0 (never sliding) the IMM must be the rolling filter of slipkf.py, launch by launch.
  reference  the IMM against a separate textbook implementation in plain Python (numerical Jacobians), and the constant-velocity filter likewise.
  grad       exact gradients against central differences.
  online     the online class against the batch code, and its time per camera frame.
Usage: python3 experiments/step_11b_check_opponents.py limit|reference|grad|online"""
import ctypes, math, sys, time
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
import immkf as I, slipkf as K
from step_10a_check_slipkf import SPLIT, recs, geo, prepare
IDS = SPLIT["train"][100:140]; num = dict(I.default(False, True), a0=.45, k=.05, e_wall=.75, e_arm=.65, beta=.02, c_t=.9, sigma=.006, q=.05, q_sl=.4, sig_b=.15, a_sl=.25, p0=.35, p_b=.7, tau=.15, r_s=.3, s_l=.5, q_mu=.01)


def limit():
    for cond in ("ideal", "dropout_silent_noisy"):
        D = K.make_data(recs(IDS, cond), (0.2, 0.5, 1.0), prepare); a, b = I.launch_rms(dict(num, p0=0., p_b=0., r_s=0.), D, geo, 0), K.launch_rms({k: num.get(k, 0.) for k in K.NAMES}, D, geo, False)
        print(f"  {cond}: {np.isfinite(b[:, 1]).sum()} launches, largest difference to the rolling filter {1000 * np.nanmax(np.abs(a - b)):.1e} mm; sliding switched on changes the error by up to {1000 * np.nanmax(np.abs(I.launch_rms(num, D, geo, 0) - b)):.0f} mm")


def move(x, h, th, sliding):
    """One mode, one step: the rolling law of slipkf.py; sliding = the same with a constant deceleration.  Returns the state and 'hit'."""
    t = K._th({**{k: th.get(k, 0.) for k in K.NAMES}, **(dict(k=0.) if sliding else {})}); s = np.zeros(9); s[:4] = x[:4]; s[7] = math.log(th["a_sl"] * 9.81) if sliding else x[4]; free = s.copy()
    K._core.slipkf_move(K._p(s), ctypes.c_double(h), 1, K._p(t), K._p(geo), 0); far = K.geometry(1e6, None); K._core.slipkf_move(K._p(free), ctypes.c_double(h), 1, K._p(t), K._p(far), 0); return np.r_[s[:4], x[4]], bool(np.abs(s[2:4] - free[2:4]).max() > 1e-12)      # an impact changes the velocity (being pushed out of the box does not)


def textbook(r, D, l, th, clip=True):
    """IMM of one launch, written independently: transition matrix, mixing, two Kalman filters, mode probabilities; forecast without detections."""
    R = th["sigma"] ** 2 * np.eye(2); H = np.eye(2, 5); X = mu = P = None; hs, err = 0.5, []; first = None; last = None
    for k, t in enumerate(r["t_capture"][:6 * D["nb"][l]]):
        z = r["xy"][k] if r["valid"][k] else None
        if z is not None and last is not None and (z == last).all(): z = None
        if z is not None: last = z.copy()
        if X is None:
            if z is None: continue
            if first is None: first = (t, z.copy()); continue
            dt = t - first[0]; x = np.r_[z, (z - first[1]) / dt, math.log(th["a0"])]; s2 = th["sigma"] ** 2; C = np.zeros((5, 5)); C[:2, :2] = s2 * np.eye(2); C[2:4, 2:4] = (2 * s2 / dt ** 2 + .0025) * np.eye(2); C[:2, 2:4] = C[2:4, :2] = s2 / dt * np.eye(2); C[4, 4] = th["s_l"] ** 2
            X, P, mu = [x.copy(), x.copy()], [C.copy(), C.copy()], np.array([1 - th["p0"], th["p0"]])
        else:
            h = t - r["t_capture"][k - 1]; Xp, Pp, T = [], [], np.zeros((2, 2))
            for i in (0, 1):
                x, hit = move(X[i], h, th, i == 1); F = np.stack([(move(X[i] + e, h, th, i == 1)[0] - move(X[i] - e, h, th, i == 1)[0]) / 2e-6 for e in 1e-6 * np.eye(5)], 1); q = th["q_sl" if i else "q"] * h; Q = np.zeros((5, 5)); Q[:2, :2] = q * h * h / 3 * np.eye(2); Q[:2, 2:4] = Q[2:4, :2] = q * h / 2 * np.eye(2)
                Q[2:4, 2:4] = (q + hit * th["sig_b"] ** 2 * (X[i][2] ** 2 + X[i][3] ** 2)) * np.eye(2); Q[4, 4] = th["q_mu"] * h; Xp.append(x); Pp.append(F @ P[i] @ F.T + Q); slide = th["p_b"] if hit else (math.exp(-h / th["tau"]) if i else 1 - math.exp(-h * th["r_s"])); T[i] = 1 - slide, slide
            c = mu @ T; W = T * mu[:, None] / c; X = [sum(W[i, j] * Xp[i] for i in (0, 1)) for j in (0, 1)]; P = [sum(W[i, j] * (Pp[i] + np.outer(Xp[i] - X[j], Xp[i] - X[j])) for i in (0, 1)) for j in (0, 1)]; mu = c
            if z is not None:
                L = np.zeros(2)
                for j in (0, 1): S = H @ P[j] @ H.T + R; G = P[j] @ H.T @ np.linalg.inv(S); y = z - X[j][:2]; L[j] = math.exp(-.5 * y @ np.linalg.solve(S, y)) / math.sqrt(np.linalg.det(S)); X[j] = X[j] + G @ y; X[j][4] = np.clip(X[j][4], -4, 1.5) if clip else X[j][4]; A = np.eye(5) - G @ H; P[j] = A @ P[j] @ A.T + G @ R @ G.T
                mu = c * L / (c @ L)
        if k % 6 or not D["ok"][D["off"][l] // 6 + k // 6, 0]: continue
        Y, m, tau = [x.copy() for x in X], mu.copy(), D["tau"][D["off"][l] // 6 + k // 6] + hs; n = 50; h = tau / n
        for _ in range(n):
            N, T = [], np.zeros((2, 2))
            for i in (0, 1): x, hit = move(Y[i], h, th, i == 1); N.append(x); slide = th["p_b"] if hit else (math.exp(-h / th["tau"]) if i else 1 - math.exp(-h * th["r_s"])); T[i] = 1 - slide, slide
            c = m @ T; Y = [sum(T[i, j] * m[i] / c[j] * N[i] for i in (0, 1)) for j in (0, 1)]; m = c
        err.append(((m[0] * Y[0] + m[1] * Y[1])[:2] - D["tg"][D["off"][l] // 6 + k // 6]) ** 2)
    return math.sqrt(np.sum(err) / len(err))


def reference(n=8):
    for cond in ("ideal", "dropout_silent_noisy"):
        r = recs(IDS[:n], cond); D = K.make_data(r, (0.5,), prepare); b = I.launch_rms(num, D, geo, 0)[:, 0]; a = np.array([textbook(r[l], D, l, num) for l in range(n)]); print(f"  IMM, {cond}: {n} launches, errors {1000 * b.min():.0f} - {1000 * b.max():.0f} mm, largest difference to the textbook version {1000 * np.abs(a - b).max():.1e} mm", flush=True)
        c = I.launch_rms(dict(sigma=.01, q=2.), D, geo, 1)[:, 0]; e = []
        for l in range(n):                                # constant velocity: matrices written out
            Z = r[l]; x = P = first = last = None; s = []
            for k, t in enumerate(Z["t_capture"][:6 * D["nb"][l]]):
                z = Z["xy"][k] if Z["valid"][k] else None
                if z is not None and last is not None and (z == last).all(): z = None
                if z is not None: last = z.copy()
                if x is None:
                    if z is None: continue
                    if first is None: first = (t, z.copy()); continue
                    dt = t - first[0]; x = np.r_[z, (z - first[1]) / dt]; P = np.kron([[1e-4, 1e-4 / dt], [1e-4 / dt, 2e-4 / dt ** 2 + .0025]], np.eye(2))
                else:
                    h = t - Z["t_capture"][k - 1]; F = np.kron([[1, h], [0, 1]], np.eye(2)); x = F @ x; P = F @ P @ F.T + 2. * np.kron([[h ** 3 / 3, h * h / 2], [h * h / 2, h]], np.eye(2))
                    if z is not None: G = P[:, :2] @ np.linalg.inv(P[:2, :2] + 1e-4 * np.eye(2)); x = x + G @ (z - x[:2]); P = P - G @ P[:2]
                b0 = D["off"][l] // 6 + k // 6
                if k % 6 == 0 and D["ok"][b0, 0]: s.append((x[:2] + x[2:] * (D["tau"][b0] + .5) - D["tg"][b0]) ** 2)
            e.append(math.sqrt(np.sum(s) / len(s)))
        print(f"  constant velocity, {cond}: errors {1000 * c.min():.0f} - {1000 * c.max():.0f} mm, largest difference to the written-out version {1000 * np.abs(c - e).max():.1e} mm", flush=True)


def grad():
    for cond in ("ideal", "dropout_silent_noisy"):
        D = K.make_data(recs(IDS, cond), (0.5,), prepare); ok = np.flatnonzero(D["count"][:, 0])
        for name, cv, mu in (("IMM + friction", 0, 1), ("constant velocity", 1, 0)):
            on = np.isin(I.NAMES, I.active(cv, mu)); v = I.to_vec(num if not cv else dict(I.default(1, 0), sigma=.01, q=2.)); g = np.array([I.loss_grad(v, on, D, geo, cv, ids=[i])[1] for i in ok]); N = []
            for j in np.flatnonzero(on): d = np.zeros(len(v)); d[j] = 1e-6; a, b = (I.launch_rms(I.to_params(v + s * d, on), D, geo, cv, ids=ok)[:, 0] for s in (1, -1)); N.append((a - b) / 2e-6)
            e = np.abs(np.array(N).T - g[:, on]).max(1); print(f"  {cond:21s} {name:17s}: {len(e)} launches x {on.sum()} numbers, largest derivative {np.abs(g).max():.3f}; difference per launch 50 / 90 / 100 %: {np.median(e):.1e} / {np.percentile(e, 90):.1e} / {e.max():.1e}")


def online():
    r = recs(IDS[:20], "dropout_silent_noisy"); D = K.make_data(r, (0.5,), prepare); a = 1000 * I.launch_rms(num, D, geo, 0)[:, 0]; kf = I.IMMKF(num); b, tu, tf = [], [], []
    for l, Z in enumerate(r):
        kf.reset(); e = []
        for k, t in enumerate(Z["t_capture"][:6 * D["nb"][l]]):
            t0 = time.perf_counter(); kf.update(float(t), Z["xy"][k], bool(Z["valid"][k])); t1 = time.perf_counter(); tu.append(t1 - t0); q = D["off"][l] // 6 + k // 6
            if k % 6 == 0 and D["ok"][q, 0]: t1 = time.perf_counter(); f = kf.forecast(D["tau"][q] + .5); tf.append(time.perf_counter() - t1); e.append((f[0] - D["tg"][q, 0, 0]) ** 2 + (f[1] - D["tg"][q, 0, 1]) ** 2)
        b.append(1000 * math.sqrt(np.mean(e)) if e else np.nan)
    print(f"  IMM, {len(r)} launches: online against batch, largest difference {np.nanmax(np.abs(a - np.array(b))):.1e} mm; time per camera frame {1e3 * np.median(tu):.3f} ms, 0.5 s forecast {1e3 * np.median(tf):.3f} ms")


if __name__ == "__main__": print(sys.argv[1]); dict(limit=limit, reference=reference, grad=grad, online=online)[sys.argv[1]]()
