"""Does a filter hold the ball (almost no speed in its state) while the real ball moves?  How much of the lead comes from such pictures?  Usage: stick.py real_new | real_old | C"""
import sys, json, math
import numpy as np
which = sys.argv[1]; sys.argv = sys.argv[:1]; sys.path[:0] = ["experiments/real_ball", "experiments", "."]
import slipkf as K
rows = {}                                                                     # filter -> list of (hit, stuck, squared error)
if which.startswith("real"):
    import real_test as T, real_data as RD; from real_data import build, L; H = RD.load_hits(T.NEW if which == "real_new" else T.OLD); Q = json.loads(T.LOCKED.read_text()); D = build(H, (0.5,))[0]; ok, tg = D["ok"].reshape(-1), D["tg"].reshape(-1, 2)
    for f in ("roll+mu", "slip+mu"):
        R = rows[f] = []
        for i, h in enumerate(H):
            e = K.SlipKF(Q[f]["numbers"], f[0] == "s", L=L, obs=None); a = D["off"][i] // 6
            for k in range(6 * D["nb"][i]):
                if k < len(h["t"]): e.update(h["t"][k], h["Z"][k] if h["use"][k] else None, bool(h["use"][k]))
                if k % 6 == 0 and ok[a + k // 6]: R.append((i, math.hypot(*e._S[2:4]), ((np.array(e.forecast(0.5)[:2]) - tg[a + k // 6]) ** 2).sum(), e._S[0], e._P[2, 2]))
else:
    import step_10b_learn as S10
    ids = (S10.SPLIT["val"] + S10.SPLIT["test"])[::2]; J = {f: min((json.load(open(f"outputs/step3/B_all_real/{f}_s{j}.json")) for j in range(3)), key=lambda r: r["train_error"])["numbers"] for f in ("roll+mu", "slip+mu")}
    for f in J:
        R = rows[f] = []
        for i in ids:
            raw = np.load(f"outputs/{S10.SETS['C']}/launch_{i:04d}.npz"); r = S10.apply_condition(S10.CAM, raw, S10.CONDITIONS["all_real"], 1000 + i); tc, use, xy = r["t_capture"], r["valid"], r["xy"]; TT, X, V = raw["t_phys"].astype(float), raw["pos"][:, :2].astype(float), raw["vel"][:, :2].astype(float); at = lambda A, t: np.array([np.interp(t, TT, A[:, j]) for j in (0, 1)]); e = K.SlipKF(J[f], f[0] == "s"); first = None
            for k in range(len(tc)):
                e.update(float(tc[k]), xy[k] if use[k] else None, bool(use[k])); first = tc[k] if first is None and use[k] else first
                if k % 6 or first is None or tc[k] - first < 0.1 or not e._on or tc[k] + 0.54 > TT[-1] or math.hypot(*at(V, tc[k] + 0.04)) < 0.2: continue
                R.append((i, math.hypot(*e._S[2:4]), ((np.array(e.forecast(0.54)[:2]) - at(X, tc[k] + 0.54)) ** 2).sum(), e._S[0], e._P[2, 2]))
A = {f: np.array(r) for f, r in rows.items()}; a, b = A["roll+mu"], A["slip+mu"]; assert (a[:, 0] == b[:, 0]).all(); g = lambda x, m: 1000 * np.mean([np.sqrt(x[m & (a[:, 0] == i), 2].mean()) for i in np.unique(a[:, 0]) if (m & (a[:, 0] == i)).any()]); al = np.ones(len(a), bool)
print(f"{which}: {len(a)} scored pictures. all pictures: roll+mu {g(a, al):.1f}, slip+mu {g(b, al):.1f} mm, difference {g(b, al) - g(a, al):+.1f}")
for lim in (0.02, 0.05, 0.1): s, t = a[:, 1] < lim, b[:, 1] < lim; m = ~(s | t); print(f"   filter speed below {lim} m/s: roll+mu {100 * s.mean():.2f} % of the pictures, slip+mu {100 * t.mean():.2f} %; without all these pictures: {g(a, m):.1f} -> {g(b, m):.1f} mm, difference {g(b, m) - g(a, m):+.1f}")
print("   smallest velocity variance in the state (must be above 0):", f"{a[:, 4].min():.2g}, {b[:, 4].min():.2g}")
