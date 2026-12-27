"""Is an extended Kalman filter good enough for this problem, or does a particle filter with the same physics forecast better?  (Review of the whole work, 2026-12-27.  Nobody checked this before.)
Same law, same learned constants, same noise model, same recordings.  The constants learned for the forecast fix only the RATIOS of the noise, a particle filter needs their true size: all noise numbers get the common factor
that was measured on B for an honest NIS (experiments/review_2026-12-25/nis, 0.041 for our filter and 0.123 for the rolling filter with the realistic camera; the forecast of the Kalman filter changes by less than 0.1 mm).
Forecast of the particle filter: mean of the moved particles.
First look on 8 launches (Kalman filter 22.1 mm at 0.5 s): with the honest noise the particle filter needs very many particles: 42.9 mm with 1000, 30.3 with 5000, 28.7 and 29.8 with 20 000, 25.8 with 100 000.
Therefore also a second version with the noise as learned (the same ratios, everything 5 times larger): its particles are spread more widely.
Rules, written before the first run on all launches: simulator C, 147 development launches, realistic camera, 0.5 s ahead, 20 000 particles (forecast: 500 of them), both sizes of the noise; the better one counts for the particle filter.
"The Kalman filter is good enough" if the particle filter is not more than 2 mm better (lower end of the 95 % interval of the mean difference above -2 mm; 2 mm = a tenth of the lead over the rolling filter).  Everything is reported.
Usage: run.py LAUNCHES PARTICLES SEED [learned] [roll]"""
import sys, json, ctypes, math, subprocess, hashlib, time; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[3]; HERE = Path(__file__).resolve().parent; A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = [str(R / "experiments"), str(R)]
import numpy as np, slipkf as K, step_10b_learn as L
OUT = R / "outputs/review_particle"; OUT.mkdir(exist_ok=True); so = OUT / f"pf_{hashlib.sha1((HERE / 'pf.cpp').read_bytes()).hexdigest()[:10]}.so"
if not so.exists(): subprocess.run(["g++", *K.FLAGS, "-o", str(so), str(HERE / "pf.cpp")], check=True)
lib = ctypes.CDLL(str(so)); p = K._p; n, N, seed, slip = int(A[0]), int(A[1]), int(A[2]), "roll" not in A[3:]; f = "slip+mu" if slip else "roll+mu"
ids = (L.SPLIT["val"] + L.SPLIT["test"])[:n]; D = K.make_data([L.apply_condition(L.CAM, np.load(R / f"outputs/{L.SETS['C']}/launch_{i:04d}.npz"), L.CONDITIONS["all_real"], 1000 + i) for i in ids], L.HS3, L.prepare)
th = min((json.load(open(R / f"outputs/step3/B_all_real/{f}_s{j}.json")) for j in range(3)), key=lambda r: r["train_error"])["numbers"]; c = 1.0 if "learned" in A[3:] else json.loads((R / f"experiments/review_2026-12-25/nis/{f}_all_real.json").read_text())["factor"]
hon = {k: v * c if k in ("q", "q_w", "q_mu") else v * math.sqrt(c) if k in ("sigma", "sig_b", "sig_w", "s0", "s_l") else v for k, v in th.items()}; hs = D["hs"]; H = np.array(hs, float); nst = np.array([math.ceil((h - g) / 0.01 - 1e-9) for g, h in zip((0.0, *hs[:-1]), hs)], np.int32)
q = np.arange(D["n"], dtype=np.int32); e = np.zeros((len(q), 3)); t = time.time(); lib.pf_batch(len(q), p(q), *(p(D[k]) for k in ("nb", "off", "k2", "z12", "dt12", "z", "use", "dt", "ok", "tg", "tau")), 3, p(H), p(nst), p(K._th(hon)), p(L.GEO), int(slip), N, min(N, 500), seed, p(e), 2); t = time.time() - t
E = {"particle": 1000 * np.sqrt(np.where(D["count"] > 0, e / np.maximum(D["count"], 1), np.nan)), "kalman": 1000 * K.launch_rms(hon, D, L.GEO, slip), "kalman, as learned": 1000 * K.launch_rms(th, D, L.GEO, slip)}
print(f"{f}, {np.isfinite(E['kalman'][:, 1]).sum()} launches, {N} particles, noise {'as learned' if c == 1 else 'honest'}, seed {seed} ({t:.0f} s): " + "; ".join(f"{k} {np.nanmean(v, 0).round(1)}" for k, v in E.items()) + " mm at 0.2 / 0.5 / 1.0 s")
for i, h in enumerate(hs):
    d = E["particle"][:, i] - E["kalman"][:, i]; d = d[np.isfinite(d)]; r = np.random.default_rng(7); m = d[r.integers(0, len(d), (20000, len(d)))].mean(1); print(f"   particle - kalman, {h} s: {d.mean():+.1f} [{np.percentile(m, 2.5):+.1f}, {np.percentile(m, 97.5):+.1f}], median {np.median(d):+.1f}, particle filter better in {(d < 0).sum()} of {len(d)}")
np.savez_compressed(OUT / f"{f}_{n}_{N}_{seed}{'_learned' if c == 1 else ''}.npz", **{k.replace(', ', '_').replace(' ', '_'): v for k, v in E.items()})
