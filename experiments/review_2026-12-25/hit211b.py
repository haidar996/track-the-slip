import sys, json
import numpy as np
sys.path[:0] = ["experiments/real_ball", "experiments", "."]; import real_test as T, real_data as RD, slipkf as K
from real_data import build, L, GEO
q = json.loads(T.LOCKED.read_text())["roll+mu"]["numbers"]; H = RD.load_hits(T.NEW); h = H[211]; D = build([h], T.HS)[0]; ok, tg = D["ok"].reshape(-1, 3), D["tg"].reshape(-1, 3, 2)
def run(Z):
    f = K.SlipKF(q, False, L=L, obs=None); e = []; F = []
    for k in range(6 * D["nb"][0]):
        if k < len(h["t"]): f.update(h["t"][k], Z[k] if h["use"][k] else None, bool(h["use"][k]))
        if k % 6 == 0 and ok[k // 6, 0]: p = f.forecast(0.2); e.append(1000 * np.hypot(*(np.array(p[:2]) - tg[k // 6, 0]))); F.append((k // 6, f._S.copy(), p))
    return np.array(e), F
e0, F0 = run(h["Z"]); print("batch program, this hit alone:", np.round(1000 * K.launch_rms(q, D, GEO, False), 4)[0], "| online 0.2 s:", round(float(np.sqrt((e0 ** 2).mean())), 4)); rng = np.random.default_rng(0); V = [np.sqrt((run(h["Z"] * (1 + rng.normal(size=h["Z"].shape) * 1e-15))[0] ** 2).mean()) for _ in range(300)]; v, n = np.unique(np.round(V, 3), return_counts=True); print("0.2 s error after changes of 1e-15 (relative), value: how often:", dict(zip(v.tolist(), n.tolist())))
R = [run(h["Z"] * (1 + rng.normal(size=h["Z"].shape) * 1e-15)) for _ in range(60)]; A = np.array([r[0] for r in R]); j = np.flatnonzero(np.ptp(A, axis=0) > 1e-3); print("forecasts that switch:", j, "their errors (mm):", [np.unique(np.round(A[:, i], 2)).tolist() for i in j])
for i in j[:2]: b, S, p = F0[i]; print(f"   state at that picture: x {S[0]:.6f} (wall at {L}), vx {S[2]:.6f} m/s -> time to the wall about {(L - S[0]) / S[2] if S[2] > 0 else float('nan'):.6f} s; forecast 0.2 s ahead: x {p[0]:.6f}, vx {p[2]:+.4f}")
