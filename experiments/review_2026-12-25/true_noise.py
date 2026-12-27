"""Both filters know the true shape of the camera noise (sideways 1.7 mm, radial up to 15 mm), only its scale is learned.  Learned on B, all_real, start 0; tested on 150 development launches of C.  Usage: true_noise.py FILTER"""
import sys, json, ctypes, time
import numpy as np
sys.path.insert(0, "experiments/review_2026-12-25/trueR"); import slipkf as K; assert "trueR" in K.__file__
K._core.camera(ctypes.c_double(0.3 * 2.94 / 526.6), ctypes.c_double(3.74e-3 * 2.94)); f = sys.argv[1]; sys.argv = sys.argv[:1]; sys.path[:0] = [".", "experiments"]
import step_10b_learn as L, step_11f_residual as R
assert L.K is K; t0 = time.time(); D, D3, tr, va, te = L.load("B", "all_real", 350); v, on, r = L.learn(D, tr, va, f, 0, 200, 0.08, 1); th = K.to_params(v, on); ids = L.SPLIT["val"] + L.SPLIT["test"]
C = K.make_data(R.records("C", "all_real", ids), L.HS3, L.prepare); e = 1000 * K.launch_rms(th, C, L.GEO, f.startswith("slip")); np.save(f"experiments/review_2026-12-25/trueR/{f}.npy", e); b = 1000 * K.launch_rms(th, D3, L.GEO, f.startswith("slip"), ids=va)
print(f"{f}: learning error {1000 * r['train_error']:.1f} mm; noise = {th['sigma'] / 1e-3:.1f} times the true one; C 0.2/0.5/1.0 s: {np.round(np.nanmean(e, 0), 1)} mm; B validation {np.round(np.nanmean(b, 0), 1)}; at a limit {r['at_bound']} ({time.time() - t0:.0f} s)")
