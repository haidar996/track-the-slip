"""Is the uncertainty of the filters honest?  All 5 cameras, roll+mu, slip+mu and the strongest classical opponent imm+mu (second committee review, check 8).

Rules, written before the runs (2026-12-25, user's OK 17:10):
- NIS = squared surprise of a picture, measured with the uncertainty that the filter expects, before the picture is used.  Honest: mean 2.00, 95 % below 5.99.
  Counted: pictures that the filter uses, more than 0.1 s after the first one, ball faster than 0.05 m/s.
- One common factor c for all noise numbers (variances x c, standard deviations x sqrt(c)), so that the mean NIS on B is 2.  c is measured on the development launches
  of B (validation and test part, 150) and then checked on C (150) and D (rendered, 126).  Nothing is learned again.  c is applied once and not repeated.
- 0.5 s forecast: share of the errors inside the 95 % ellipse of the filter (honest: 95 %), RMS error and the RMS error that the filter expects (every 12th picture).
- A Kalman filter hardly changes its forecast when all noise numbers get one factor.  For the IMM this is not true (its choice between the modes depends on the scale),
  so for the IMM the change of the forecast error is a result of its own.
- The covariance during the forecast is the usual linear one; for the IMM mean and covariance of the mixture.
- Everything is reported, whatever comes out.
Usage (from ball_estimation/):  nis_all.py FILTER COND     then     nis_all.py table"""
import sys, json, math, ctypes, time
import numpy as np
from pathlib import Path
A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = [".", "experiments"]
import step_10b_learn as L, immkf as I
K = L.K; d = ctypes.c_double; p = K._p; OUT = Path("experiments/review_2026-12-25/nis"); L.SETS["D"] = "raw_60hz_d_dev"; free_of_box = json.loads(Path("outputs/raw_60hz_d_dev_computed/free_of_box.json").read_text())
VAR, STD = ("q", "q_w", "q_mu", "q_sl"), ("sigma", "sig_b", "sig_w", "s0", "s_l"); ids = lambda s: [i for i in L.SPLIT["val"] + L.SPLIT["test"] if s != "D" or i in free_of_box]
scaled = lambda num, c: {k: v * c if k in VAR else v * math.sqrt(c) if k in STD else v for k, v in num.items()}


def mixture(F):
    """Mean and covariance of the position from the memory block of the IMM: twice (state 5, covariance 5 x 5), then the probability of sliding."""
    a, b, w = F[0:2], F[30:32], F[60]; e = b - a; return a + w * e, (1 - w) * F[5:30].reshape(5, 5)[:2, :2] + w * F[35:60].reshape(5, 5)[:2, :2] + w * (1 - w) * np.outer(e, e)


def ahead(F, imm, dt, steps):
    """Position and its covariance after dt without a new picture."""
    zero = np.zeros(2)
    if imm:
        X = F.F.copy()
        for _ in range(steps): I._core.immkf_frame(p(X), d(dt / steps), p(zero), 0, p(F.th), p(F.ths), p(F.geo))
        return mixture(X)
    S, C = F._S.copy(), F._P.copy()
    for _ in range(steps): K._core.slipkf_frame(p(S), p(C), d(dt / steps), p(zero), 0, p(F.th), p(F.geo), F.slip, 1)
    return S[:2], C[:2, :2]


def run(s, cond, f, num):
    imm = f.startswith("imm"); nis, nees, err, sig = [], [], [], []
    for i in ids(s):
        raw = np.load(f"outputs/{L.SETS[s]}/launch_{i:04d}.npz"); r = L.apply_condition(L.CAM, raw, L.CONDITIONS[cond], 1000 + i); T, X, V = raw["t_phys"].astype(float), raw["pos"][:, :2].astype(float), raw["vel"][:, :2].astype(float); tc, ok, xy = r["t_capture"], r["valid"], r["xy"]
        fast = np.hypot(*(np.interp(tc, T, V[:, j]) for j in (0, 1))) > 0.05; later = np.stack([np.interp(tc + 0.5, T, X[:, j]) for j in (0, 1)], 1); F = I.IMMKF(num) if imm else K.SlipKF(num, f.startswith("slip")); R = np.eye(2) * num["sigma"] ** 2; first = old = None
        for k in range(len(tc)):
            new = bool(ok[k]) and not (old is not None and xy[k, 0] == old[0] and xy[k, 1] == old[1])                  # an identical repeated picture is not used by any filter
            if new and F._on and fast[k] and tc[k] - first > 0.1: m, C = ahead(F, imm, tc[k] - F.t, max(1, math.ceil((tc[k] - F.t) / 0.02 - 1e-9))); y = xy[k] - m; nis.append(y @ np.linalg.solve(C + R, y))
            F.update(float(tc[k]), xy[k] if ok[k] else None, bool(ok[k]))
            if new: old = xy[k].copy(); first = tc[k] if first is None else first
            if k % 12 or first is None or tc[k] - first < 0.1 or not F._on or tc[k] + 0.5 > T[-1] or not fast[k]: continue
            m, C = ahead(F, imm, 0.5, 50); e = m - later[k]; nees.append(e @ np.linalg.solve(C, e)); err.append(e @ e); sig.append(np.trace(C))
    a, b = np.array(nis), np.array(nees); return dict(nis=float(a.mean()), nis_in=float((a < 5.991).mean()), pictures=len(a), nees_median=float(np.median(b)), in95=float((b < 5.991).mean()), forecasts=len(b), rms=1000 * math.sqrt(np.mean(err)), expected=1000 * math.sqrt(np.mean(sig)))


def one(f, cond):
    t = time.time(); num = min((json.load(open(f"outputs/{'step3_opponents' if f.startswith('imm') else 'step3'}/B_{cond}/{f}_s{j}.json")) for j in range(3)), key=lambda r: r["train_error"])["numbers"]; out = dict(filter=f, cond=cond, sigma_mm=1000 * num["sigma"], B=run("B", cond, f, num))
    c = out["B"]["nis"] / 2; q = scaled(num, c); out.update(factor=c, sigma_new_mm=1000 * q["sigma"], B_new=run("B", cond, f, q)); [out.update({s: run(s, cond, f, num), s + "_new": run(s, cond, f, q)}) for s in "CD"]; OUT.mkdir(exist_ok=True); (OUT / f"{f}_{cond}.json").write_text(json.dumps(out)); print(f"{f} {cond}: factor {c:.3f}, sigma {out['sigma_mm']:.1f} -> {out['sigma_new_mm']:.1f} mm; C: NIS {out['C']['nis']:.2f} -> {out['C_new']['nis']:.2f} ({time.time() - t:.0f} s)", flush=True)


def table():
    for f in ("roll+mu", "slip+mu", "imm+mu"):
        print(f"\n{f}\n  camera                 factor   sigma (mm)      | set  NIS learned -> with factor   below 5.99    | 0.5 s: inside the 95 % ellipse    RMS error (mm)     expected (mm)")
        for c in L.CONDS:
            r = json.loads((OUT / f"{f}_{c}.json").read_text())
            for s in "BCD":
                a, b = r[s], r[s + "_new"]; h = f"{c:22s} {r['factor']:6.3f}   {r['sigma_mm']:5.1f} -> {r['sigma_new_mm']:5.1f}" if s == "B" else " " * 47
                print(f"  {h:47s} | {s}    {a['nis']:6.2f} -> {b['nis']:5.2f}            {100 * a['nis_in']:5.1f} -> {100 * b['nis_in']:5.1f} % | {100 * a['in95']:5.1f} -> {100 * b['in95']:5.1f} %              {a['rms']:6.2f} -> {b['rms']:6.2f}   {a['expected']:6.1f} -> {b['expected']:6.1f}   ({b['pictures']} pictures, {b['forecasts']} forecasts)")


table() if A[0] == "table" else one(*A)
