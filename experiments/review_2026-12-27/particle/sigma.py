"""Second check: is an extended Kalman filter good enough?  The particle filter (run.py) was limited by the number of its particles.  The usual small alternative is a sigma-point filter: same law, same learned constants, same noise model, same
recordings, but no derivative: 18 points go through the motion law and the impact, each on its own.
Eight versions, so that the opponent gets every chance: spread of the points alpha = 1 (cubature filter) or 0.5 (unscented filter), noise as learned or with the common factor of the honest NIS, forecast from the mean state or as the mean of the moved
points.  THE BEST OF THE EIGHT COUNTS for the sigma-point filter (chosen on the same launches, in its favour).
Rule, written before the first run (same as for the particle filter): simulator C, 147 development launches, realistic camera, 0.5 s ahead.  "The extended Kalman filter is good enough" if the best version is not more than 2 mm better (lower end of the 95 %
interval of the mean difference above -2 mm).  The same for simulator B as a second look.  Everything is reported.  Usage: sigma.py"""
import sys, json, ctypes, math, subprocess, hashlib; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[3]; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(R / "experiments"), str(R)]
import numpy as np, slipkf as K, step_10b_learn as L
OUT = R / "outputs/review_particle"; OUT.mkdir(exist_ok=True); so = OUT / f"sigma_{hashlib.sha1((HERE / 'sigma.cpp').read_bytes()).hexdigest()[:10]}.so"
if not so.exists(): subprocess.run(["g++", *K.FLAGS, "-o", str(so), str(HERE / "sigma.cpp")], check=True)
lib = ctypes.CDLL(str(so)); p = K._p; ids = L.SPLIT["val"] + L.SPLIT["test"]; store = {}
def boot(d): d = d[np.isfinite(d)]; r = np.random.default_rng(7); m = d[r.integers(0, len(d), (20000, len(d)))].mean(1); return f"{d.mean():+.1f} [{np.percentile(m, 2.5):+.1f}, {np.percentile(m, 97.5):+.1f}], sigma-point filter better in {(d < 0).sum()} of {len(d)}"
def main():
    for f, slip in (("slip+mu", True), ("roll+mu", False)):
        th = min((json.load(open(R / f"outputs/step3/B_all_real/{f}_s{j}.json")) for j in range(3)), key=lambda r: r["train_error"])["numbers"]; c = json.loads((R / f"experiments/review_2026-12-25/nis/{f}_all_real.json").read_text())["factor"]
        hon = {k: v * c if k in ("q", "q_w", "q_mu") else v * math.sqrt(c) if k in ("sigma", "sig_b", "sig_w", "s0", "s_l") else v for k, v in th.items()}
        for s in "CB":
            D = K.make_data([L.apply_condition(L.CAM, np.load(R / f"outputs/{L.SETS[s]}/launch_{i:04d}.npz"), L.CONDITIONS["all_real"], 1000 + i) for i in ids], L.HS3, L.prepare); hs = D["hs"]; H = np.array(hs, float); nst = np.array([math.ceil((h - g) / 0.01 - 1e-9) for g, h in zip((0.0, *hs[:-1]), hs)], np.int32)
            q = np.arange(D["n"], dtype=np.int32); ekf = 1000 * K.launch_rms(th, D, L.GEO, slip); E = {}; rms = lambda e: 1000 * np.sqrt(np.where(D["count"] > 0, e / np.maximum(D["count"], 1), np.nan))
            for noise, n in (("as learned", th), ("honest", hon)):
                for a in (1.0, 0.5):
                    e, e2 = np.zeros((len(q), 3)), np.zeros((len(q), 3)); lib.ut_batch(len(q), p(q), *(p(D[k]) for k in ("nb", "off", "k2", "z12", "dt12", "z", "use", "dt", "ok", "tg", "tau")), 3, p(H), p(nst), p(K._th(n)), p(L.GEO), int(slip), 1, ctypes.c_double(a), p(e), p(e2), 2)
                    E[f"noise {noise}, alpha {a}, mean state"] = rms(e); E[f"noise {noise}, alpha {a}, moved points"] = rms(e2)
            print(f"\n{f}, simulator {s}, {np.isfinite(ekf[:, 1]).sum()} launches: extended Kalman filter {np.nanmean(ekf, 0).round(1)} mm at 0.2 / 0.5 / 1.0 s"); best = min(E, key=lambda k: np.where(np.isfinite(E[k][:, 1]), E[k][:, 1], 1000.0)[np.isfinite(ekf[:, 1])].mean())
            for k, v in E.items(): print(f"   {k:44s} {np.nanmean(v, 0).round(1)}   not a number: {(np.isfinite(ekf[:, 1]) & ~np.isfinite(v[:, 1])).sum()}" + ("   <- best" if k == best else ""))
            for i, h in enumerate(hs): print(f"   best version - extended Kalman filter, {h} s: {boot(E[best][:, i] - ekf[:, i])}")
            store.update({f"{f}|{s}|ekf": ekf, f"{f}|{s}|best": E[best]})
    np.savez_compressed(OUT / "sigma.npz", **store)
main()
