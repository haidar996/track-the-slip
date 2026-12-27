"""Checks of the extended filter copy, before anything is learned.   test_xkf.py same|grad|bend|hop|hollow|starts|freeze      (from ball_estimation/, XKF=lam,kap,hop,grip,bank,bend)"""
import sys, os, json, glob, math, importlib.util; sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent; R = HERE.parents[2]; WHAT = sys.argv[1]; sys.argv = sys.argv[:1]; os.environ["XKF"] = "lam,kap,hop,grip,bank,bend,blank,forget,mid,back,fast"; sys.path[:0] = [str(HERE), str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import numpy as np
import slipkf as X; assert "xkf" in X.__file__
sp = importlib.util.spec_from_file_location("slipkf_locked", R / "slipkf.py"); K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
import real_data as RD, step_10b_learn as L, step_11f_residual as RS
best = lambda p: min((json.loads(Path(x).read_text()) for x in glob.glob(str(R / p))), key=lambda r: r["train_error"])["numbers"]
mm = lambda e: np.round(1000 * np.nanmean(e, 0), 2)
if WHAT == "same":
    H = RD.load_hits(); D = RD.build(H, L.HS3)[0]
    for f in ("slip+mu", "roll+mu"): n = best(f"outputs/real_ball/learned_v2/{f}_foldall_s?.json"); s = f.startswith("slip"); a, b = K.launch_rms(n, D, RD.GEO, s), X.launch_rms(n, D, RD.GEO, s); print(f"real hits, {f}: locked {mm(a)}, copy with everything off {mm(b)}, largest difference {1000 * np.nanmax(np.abs(a - b)):.1e} mm")
    for s in "BCA":
        D = K.make_data(RS.records(s, "all_real", L.SPLIT["test"]), L.HS3, L.prepare)
        for f in ("slip+mu", "roll+mu"): n = best(f"outputs/step3/B_all_real/{f}_s?.json"); q = f.startswith("slip"); a, b = K.launch_rms(n, D, L.GEO, q), X.launch_rms(n, D, L.GEO, q); print(f"{s}, {f}: locked {mm(a)}, copy {mm(b)}, largest difference {1000 * np.nanmax(np.abs(a - b)):.1e} mm")
    n = best("outputs/step3/B_all_real/slip+mu_s?.json"); a, b = K.launch_rms(n, D, L.GEO, True), X.launch_rms(n | dict(kap=.4), D, L.GEO, True); print(f"inertia 0.4 written as a number: largest difference {1000 * np.nanmax(np.abs(a - b)):.1e} mm")
elif WHAT == "grad":
    n = best("outputs/real_ball/learned_v2/slip+mu_foldall_s?.json"); H = RD.load_hits()[:12]; D = RD.build(H, (0.5,))[0]; on = np.isin(X.NAMES, X.active(True, True, False)) & ~np.isin(X.NAMES, ["vb", "pb", "beta"]); print(on.sum(), "numbers:", [k for k, o in zip(X.NAMES, on) if o])          # vb, pb: see the test bend
    th = X.default(True, True, False) | n | dict(s0=.2, mu_w=.3, lam=.2, kap=.5, hop=.8, grip=.15, cn=.05, b0=.3, b1=-.4, s_m=0.0, vb=1.2, pb=.7, ef=.4, beta=0.0, tb=.06, fg=1.5, sh2=.45, sh3=1.2, bv=.2); import learn as LE; D["cam"] = LE.cams(H); v = X.to_vec(th); l, g = X.loss_grad(v, on, D, RD.GEO, True); worst = 0
    for i in np.flatnonzero(on):
        d = []
        for h in (1e-5, 1e-6): u, w = v.copy(), v.copy(); u[i] += h; w[i] -= h; d.append((X.loss_grad(u, on, D, RD.GEO, True)[0] - X.loss_grad(w, on, D, RD.GEO, True)[0]) / (2 * h))
        e = min(abs(x - g[i]) for x in d) / max(1e-6, abs(g[i])); worst = max(worst, e); print(f"   {X.NAMES[i]:7s} exact {g[i]:+.6e}   differences {d[0]:+.6e} {d[1]:+.6e}   {e:.1e}")
    print("largest relative difference", f"{worst:.1e}")
elif WHAT == "bend":                                      # the new bounce formula: (1) derivatives in the rolling filter, (2) speed after / before the wall against the formula written by hand, (3) also in the slip filter
    n = best("outputs/real_ball/learned_v2/roll+mu_foldall_s?.json"); H = RD.load_hits()[:30]; D = RD.build(H, (0.5,))[0]; on = np.isin(X.NAMES, X.active(False, True, False)); th = X.default(False, True, False) | n | dict(vb=1.2, pb=.7, beta=0.0); v = X.to_vec(th); l, g = X.loss_grad(v, on, D, RD.GEO, False); worst = 0
    for i in np.flatnonzero(on):
        d = []
        for h in (1e-5, 1e-6): u, w = v.copy(), v.copy(); u[i] += h; w[i] -= h; d.append((X.loss_grad(u, on, D, RD.GEO, False)[0] - X.loss_grad(w, on, D, RD.GEO, False)[0]) / (2 * h))
        e = min(abs(x - g[i]) for x in d) / max(1e-6, abs(g[i])); worst = max(worst, e); print(f"   {X.NAMES[i]:7s} exact {g[i]:+.6e}   differences {d[0]:+.6e} {d[1]:+.6e}   {e:.1e}")
    print("rolling filter, largest relative difference", f"{worst:.1e}"); d = X.ctypes.c_double
    for slip in (0, 1):
        for v in (.3, 1., 2., 4.):
            t = X._th(th | dict(a0=1e-9, k=0.0, mu_s=.03)); S = np.zeros(X.NX); S[:4] = RD.L - 1e-7, 0.0, v, 0.0; S[5] = v; S[7] = -30.; X._core.slipkf_move(X._p(S), d(2e-6), 1, X._p(t), X._p(RD.GEO), slip); e = th["e_wall"] * (1 + (v / 1.2) ** 2) ** -.35; print(f"   {'slip' if slip else 'rolling'} filter, {v} m/s: after / before {-S[2] / v:.6f}, formula {e:.6f}, difference {abs(-S[2] / v - e):.1e}"); assert abs(-S[2] / v - e) < 1e-4
elif WHAT == "hop":                                       # hop, landing and camera view against an independent calculation in Python (small time steps, written from the text and not from the C++ code)
    d, p = X.ctypes.c_double, X._p; n = dict(sigma=.004, q=.05, sig_b=.05, a0=.3, k=0.0, e_wall=.6, mu_s=.25, mu_w=.9, q_w=.05, sig_w=.05, s0=.3, s_l=.3, q_mu=1e-4, hop=1.1, ef=.5); g, Lw = 9.81, RD.L
    def world(x, v, w, T, dt=1e-5):                       # 1D: ball moves to the wall at +L with speed v and surface speed w of its spin (w = v: it rolls); returns place, speed, height after the time T
        z = u = 0.0
        for _ in range(int(round(T / dt))):
            if z <= 0 and u <= 0:
                s = v - w; f = .25 * g * np.sign(s) if abs(s) > 1e-3 else 0.0; r = 0.0 if f else .3 * np.sign(v); v -= (f + r) * dt; w += (2.5 * f - r) * dt
                if not f: w = v
            else:
                u -= g * dt; z += u * dt
                if z <= 0 and u < 0:                      # landing: friction impulse mu (1 + ef) |u|, at most what stops the slip
                    s = v - w; j = min(.25 * 1.5 * -u, abs(s) / 3.5) * np.sign(s); v -= j; w += 2.5 * j; z = 0.0; u = -.5 * u
                    if u < .06: u = 0.0
            x += v * dt
            if x > Lw and v > 0: j = min(2 / 7 * abs(w), .9 * 1.6 * v) * np.sign(w); u += 1.1 * j; w -= 2.5 * j; v = -.6 * v; x = Lw; z = max(z, 1e-12) if u > 0 else z
        return x, v, z
    for v0, sh in ((.8, 1.), (2., 1.), (3.5, 1.), (3.5, .3), (5., 0.)):
        for T in (.12, .3, .6):
            S = np.zeros(X.NX); S[:4] = Lw - .05 * v0, 0.0, v0, 0.0; S[5] = sh * v0; S[7] = math.log(.3); S2 = S.copy(); X._core.slipkf_move(p(S2), d(T), int(T / .01), p(X._th(n)), p(RD.GEO), 1); X._core.slipkf_move(p(S), d(T), int(T / .001), p(X._th(n)), p(RD.GEO), 1); w = world(Lw - .05 * v0, v0, sh * v0, T); print(f"   {v0} m/s, rolls {sh}, after {T} s: place {1000 * (S[0] - Lw):8.1f} mm (Python {1000 * (w[0] - Lw):8.1f}), speed {S[2]:+.3f} ({w[1]:+.3f}), height {1000 * S[9]:5.1f} mm ({1000 * w[2]:5.1f}); place with the usual steps of 10 ms {1000 * (S2[0] - Lw):8.1f}"); assert abs(S[0] - w[0]) < 2.5e-3 and abs(S[9] - w[2]) < 5e-4 and abs(S2[0] - w[0]) < 1e-2
    # one update in the air against the textbook formula with a numerical derivative of the camera view
    rng = np.random.default_rng(1); A = rng.normal(size=(X.NX, X.NX)) * .02; P = A @ A.T; S = np.array([5.8, 1.2, -1.5, .3, 0, 1., .1, -1., 0, .03, .2]); cam = np.array([.9, -.4, 6.4]); see = lambda s: s[:2] + (s[:2] - cam[:2]) * s[9] / (cam[2] - s[9]); J = np.stack([(see(S + 1e-6 * e) - see(S - 1e-6 * e)) / 2e-6 for e in np.eye(X.NX)], 1); z = see(S) + [.01, -.006]
    V = J @ P @ J.T + n["sigma"] ** 2 * np.eye(2); G = P @ J.T @ np.linalg.inv(V); s1, p1 = S + G @ (z - see(S)), P - G @ J @ P; a, b = S.copy(), P.copy(order="C"); X._core.slipkf_frame_cam(p(a), p(b), d(0.0), p(z), 1, p(X._th(n | dict(q=0., q_w=0., q_mu=0.))), p(RD.GEO), 1, 1, p(cam)); print(f"update in the air: largest difference of the state {np.abs(a - s1).max():.1e}, of the covariance {np.abs(b - p1).max():.1e}"); assert np.abs(a - s1).max() < 1e-7 and np.abs(b - p1).max() < 1e-9
    import learn as LE; H = RD.load_hits(); C = LE.cams(H); D = RD.build(H, L.HS3)[0]; m = best("outputs/real_ball/learned_v2/slip+mu_foldall_s?.json") | dict(hop=1.1, ef=.5); a = X.launch_rms(m, D | dict(cam=C), RD.GEO, True)      # the online filter must give the same as the fast program
    out = []
    for q, h in enumerate(H):
        o = D["ok"].reshape(-1, 3)[D["off"][q] // 6:][:D["nb"][q]].astype(bool); t = D["tg"].reshape(-1, 3, 2)[D["off"][q] // 6:][:D["nb"][q]]; F = X.SlipKF(m, True, L=RD.L, obs=None, cam=C[q]); E = [[] for _ in range(3)]
        for k in range(min(6 * len(t), len(h["t"]))):
            F.update(h["t"][k], h["Z"][k], bool(h["use"][k]))
            if k % 6 == 0:
                for j in np.flatnonzero(o[k // 6]): s = np.array(F._S); X._core.slipkf_move(p(s), d(L.HS3[j]), int(math.ceil(L.HS3[j] / .01 - 1e-9)), p(F.th), p(F.geo), 1); see = s[:2] + (s[:2] - C[q][:2]) * s[9] / (C[q][2] - s[9]); E[j].append(((see - t[k // 6, j]) ** 2).sum())
        out.append([math.sqrt(np.mean(x)) if x else np.nan for x in E])
    out = np.array(out); print("90 real hits with hop and camera view, numbers of 'none' without new learning:", mm(a), " online filter:", mm(out), f" median / largest difference {1000 * np.nanmedian(np.abs(out - a)):.1e} / {1000 * np.nanmax(np.abs(out - a)):.1e} mm;   without hop:", mm(X.launch_rms(m | dict(hop=0., ef=0.), D | dict(cam=C), RD.GEO, True)))
elif WHAT == "freeze":                                    # hop + camera view + three starts with the belief frozen at the first bounce, against three separate online filters in Python
    import learn as LE; H, nm = LE.data("free"); C = LE.cams(H); D = RD.build(H, L.HS3)[0]; D["cam"] = C; FO, _ = LE.folds(H); n = min((json.loads(p.read_text()) for p in (LE.OUT / "real_free").glob("hop+bank_fold3_s?.json")), key=lambda r: r["train_mm"])["numbers"]
    e = X.launch_rms(n | dict(fz=1.), D, RD.GEO, True); free = X.launch_rms(n, D, RD.GEO, True); p, d = X._p, X.ctypes.c_double; out = []; I = np.eye(X.NX)[:2]
    see = lambda S, c: S[:2] + (S[:2] - c[:2]) * S[9] / (c[2] - S[9])
    for q, h in enumerate(H):
        o = D["ok"].reshape(-1, 3)[D["off"][q] // 6:][:D["nb"][q]].astype(bool); g = D["tg"].reshape(-1, 3, 2)[D["off"][q] // 6:][:D["nb"][q]]; F = [X.SlipKF(n | dict(s_m=s), True, L=RD.L, obs=None, cam=C[q]) for s in (0., .5, 1.)]; lw = np.array([n["b0"], 0., n["b1"]]); E = [[] for _ in range(3)]; frozen = False
        for k in range(min(6 * len(g), len(h["t"]))):
            t, z = h["t"][k], h["Z"][k] if h["use"][k] else None; pre = []
            for f in F:
                if f._on: S, P = f._S.copy(), f._P.copy(); X._core.slipkf_frame_cam(p(S), p(P), d(t - f.t), p(np.zeros(2)), 0, p(f.th), p(f.geo), 1, 1, p(f.cam)); pre.append((S, P)); frozen |= any(f._S[i] * S[i] < 0 and abs(f._S[i - 2]) > RD.L - .3 for i in (2, 3))      # one of the starts was turned around by a wall
            if pre and z is not None and not frozen:
                for m, (S, P) in enumerate(pre):
                    G, y = I.copy(), z - S[:2]
                    if S[9] > 0: G = I * (1 + S[9] / (C[q][2] - S[9])); G[:, 9] = (S[:2] - C[q][:2]) * C[q][2] / (C[q][2] - S[9]) ** 2; y = z - see(S, C[q])
                    V = G @ P @ G.T + n["sigma"] ** 2 * np.eye(2); lw[m] -= .5 * (y @ np.linalg.solve(V, y) / n["cn"] + math.log(np.linalg.det(V)))
            for f in F: f.update(t, z, z is not None)
            if k % 6 == 0 and o[k // 6].any():
                w = np.exp(lw - lw.max()); w /= w.sum()
                for j in np.flatnonzero(o[k // 6]):
                    x = 0
                    for a, f in zip(w, F): s = np.array(f._S); X._core.slipkf_move(p(s), d(L.HS3[j]), int(math.ceil(L.HS3[j] / .01 - 1e-9)), p(f.th), p(f.geo), 1); x = x + a * see(s, C[q])
                    E[j].append(((x - g[k // 6, j]) ** 2).sum())
        out.append([math.sqrt(np.mean(x)) if x else np.nan for x in E])
    out = np.array(out); r = np.abs(out - e) * 1000; print(f"{len(H)} real hits, belief frozen at the bounce: fast program", mm(e), " separate Python filters", mm(out), f" difference: median {np.nanmedian(r):.1e}, 95 % {np.nanquantile(r, .95):.1e}, largest {np.nanmax(r):.1e} mm;   not frozen", mm(free))
elif WHAT == "hollow":
    L.SETS.update({b: f"step6_ball/{b}" for b in ("solid", "hollow")})
    for c in ("ideal", "all_real"):
        D = K.make_data(RS.records("hollow", c, L.SPLIT["test"]), L.HS3, L.prepare); n = best(f"outputs/step3/B_{c}/slip+mu_s?.json"); print(f"hollow ball, {c}: assumed 0.40 / 0.67 / 0.75: " + " / ".join(f"{1000 * np.nanmean(X.launch_rms(n | dict(kap=b), D, L.GEO, True)[:, 1]):.1f}" for b in (.4, 2 / 3, .75)) + "   stored: " + ("62.8 / 46.9 / 46.4" if c == "ideal" else "86.1 / 65.0 / 64.8"))
else:
    H = RD.load_hits(); D = RD.build(H, L.HS3)[0]; n = best("outputs/real_ball/learned_v2/slip+mu_foldall_s?.json"); c = 3.97e-2; e = X.launch_rms(n | dict(cn=c, s0=.1), D, RD.GEO, True); print("three starts (rolls, half, no spin), equal odds:", mm(e))
    # the same in Python, picture by picture, with three separate online filters
    out = []
    for q, h in enumerate(H):
        o = D["ok"].reshape(-1, 3)[D["off"][q] // 6:][:D["nb"][q]].astype(bool); g = D["tg"].reshape(-1, 3, 2)[D["off"][q] // 6:][:D["nb"][q]]; F = [X.SlipKF(n | dict(s_m=s, s0=.1), True, L=RD.L, obs=None) for s in (0., .5, 1.)]; lw = np.zeros(3); E = [[] for _ in range(3)]; p, d = X._p, X.ctypes.c_double
        for k in range(6 * len(g)):
            if k < len(h["t"]):
                t, z = h["t"][k], h["Z"][k] if h["use"][k] else None
                for m, f in enumerate(F):
                    if z is not None and f._on:
                        S, C = f._S.copy(), f._P.copy(); X._core.slipkf_frame(p(S), p(C), d(t - f.t), p(np.zeros(2)), 0, p(f.th), p(f.geo), 1, 1); V = C[:2, :2] + n["sigma"] ** 2 * np.eye(2); y = z - S[:2]; lw[m] -= 0.5 * (y @ np.linalg.solve(V, y) / c + math.log(np.linalg.det(V)))
                    f.update(t, z, z is not None)
            if k % 6 == 0:
                w = np.exp(lw - lw.max()); w /= w.sum()
                for j in np.flatnonzero(o[k // 6]): E[j].append(((sum(a * np.array(f.forecast(L.HS3[j])[:2]) for a, f in zip(w, F)) - g[k // 6, j]) ** 2).sum())
        out.append([math.sqrt(np.mean(x)) if x else np.nan for x in E])
    out = np.array(out); print("the same with separate Python filters:         ", mm(out), f"  median / 95 % / largest difference {1000 * np.nanmedian(np.abs(out - e)):.1e} / {1000 * np.nanquantile(np.abs(out - e), .95):.1e} / {1000 * np.nanmax(np.abs(out - e)):.1e} mm (long gaps between pictures are bridged differently)")
