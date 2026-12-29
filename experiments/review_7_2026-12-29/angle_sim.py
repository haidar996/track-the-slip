"""Review 7: why does the memory help in simulation even if the ball rolled at every bounce, but not on the real balls?  Guess, written before the run (2026-12-29): the angle.  For a ball that rolls straight to a wall the slip after the bounce is
nearly a fixed share of its new speed, and a learned constant can hold this share; at oblique hits it is not fixed.  On the real balls only 87 of 518 hits come at more than 45 degrees to the normal, and only there our filter was better (5.5 mm).
Test on the known DEVELOPMENT launches of C (147, realistic camera; the launches of the locked test are not used): forecasts for which the ball rolled at every bounce that matters, split by the largest angle of these bounces to the normal of the wall:
below 45 degrees, 45 degrees or more (the border of the analysis of the real balls).  The guess is right if the gain over the constant slip lies mainly in the oblique class.  Whatever comes out is reported.
RESULT on C: only partly right (3.5 mm below 20 degrees, 6.6 mm from 20 to 45, 8.5 mm above).  Second guess, written before its run: the constant was learned on B and is used on C.  Test: the same on the development launches of B (argument B);
if this is the other reason, the gain at straight hits is close to zero there.
Run from ball_estimation/:  python3 -W ignore -B experiments/review_7_2026-12-29/angle_sim.py [B|C]"""
import sys; sys.dont_write_bytecode = True; SIM = (sys.argv[1:] or ["C"])[0]; sys.argv = sys.argv[:1]
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/constant_slip_test"), str(R / "experiments"), str(R)]
import numpy as np, locked_test as X
import slipkf as K, step_10b_learn as L
from scipy.stats import wilcoxon
def no_spin(r):
    """B does not store the spin.  Before every bounce the deceleration shows whether the ball slides (mu_s g) or rolls (a0 (1 + k v)): the nearer of the two.  Returned: a spin that fits (rolling) or zero (sliding), only for the class."""
    T, V = r["t_phys"], r["vel"]; v = np.hypot(*V.T); dec = np.zeros(len(v)); dec[8:] = np.hypot(*(V[8:] - V[:-8]).T) / (T[8:] - T[:-8]); slides = np.abs(dec - 9.81 * float(r["phys_mu_s"])) < np.abs(dec - float(r["phys_a0"]) * (1 + float(r["phys_k"]) * v)); w = np.c_[-V[:, 1], V[:, 0], 0 * v] / 0.03; w[slides] = 0; return dict(bounces=r["bounces"], t_phys=T, vel=V, spin=w)


C, q = X.lib("slipkf_constant", X.CONST), X.numbers("all_real"); ids = L.SPLIT["val"] + L.SPLIT["test"]; raw = [np.load(R / "outputs" / L.SETS[SIM] / f"launch_{i:04d}.npz") for i in ids]; rec = [L.apply_condition(L.CAM, z, L.CONDITIONS["all_real"], 1000 + i) for i, z in zip(ids, raw)]; D = K.make_data(rec, L.HS3, L.prepare); k = X.bounce_classes([r if "spin" in r.files else no_spin(r) for r in raw], rec, D); g, o = np.full(len(k), np.nan), 0; allg = []
for r, z, n in zip(raw, rec, D["nb"]):
    b, T, V = r["bounces"].reshape(-1, 4)[:, 0], r["t_phys"], r["vel"]; j = np.clip(np.searchsorted(T, b) - 3, 0, len(T) - 1); a = np.clip(np.searchsorted(T, b) + 3, 0, len(T) - 1); v, d = V[j, :2], np.abs(V[a, :2] - V[j, :2]); x = d[:, 0] >= d[:, 1]; ang = np.degrees(np.arctan2(np.abs(np.where(x, v[:, 1], v[:, 0])), np.abs(np.where(x, v[:, 0], v[:, 1])))); allg += list(ang)          # the wall changes the velocity mainly along its normal
    for i in range(n):
        t = z["t_capture"][6 * i]; I = np.r_[np.flatnonzero((b > t) & (b <= t + D["tau"][o + i] + 0.5)), np.flatnonzero(b <= t)[-1:]].astype(int); g[o + i] = ang[I].max() if len(I) else np.nan
    o += n
rng = np.random.default_rng(1); print(f"{len(ids)} development launches of {SIM}; all bounces: {100 * np.mean(np.array(allg) > 45):.0f} % at more than 45 degrees (real balls: 17 %)")
def err(f, m):
    ok = D["ok"] * m[:, None].astype(np.uint8); d = D | dict(ok=ok, count=np.array([ok[o // 6:o // 6 + n].sum(0) for o, n in zip(D["off"], D["nb"])], D["count"].dtype))
    if f == "constant": C._core.slipkf_mode(1); return 1000 * C.launch_rms(q[f], d, L.GEO, True)[:, 1]
    return 1000 * K.launch_rms(q[f], d, L.GEO, f == "ours")[:, 1]
for name, m in (("rolled, all angles", k == 1), ("rolled, below 45 degrees", (k == 1) & (g < 45)), ("rolled, 45 degrees or more", (k == 1) & (g >= 45)), ("rolled, below 20 degrees", (k == 1) & (g < 20)), ("rolled, 20 to 45 degrees", (k == 1) & (g >= 20) & (g < 45))):
    e = {f: err(f, m) for f in ("ours", "constant", "rolling_mu")}; d = e["ours"] - e["constant"]; s = np.isfinite(d); d = d[s]; lo, hi = np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5]); print(f"   {name:28s} {int((D['ok'][:, 1].astype(bool) & m).sum()):5d} forecasts, {s.sum():3d} launches: ours {e['ours'][s].mean():.1f}, constant slip {e['constant'][s].mean():.1f}, rolling {e['rolling_mu'][s].mean():.1f} mm; ours - constant {d.mean():+.1f} mm [{lo:+.1f}, {hi:+.1f}], better in {(d < 0).sum()}, p = {wilcoxon(d, alternative='less').pvalue:.1e}")
