"""Is the rolling filter held back by the limit beta >= 0?  The same learning as in step 3 with beta >= -0.3, nothing saved in the project.  Usage: beta_check.py COND START [FILTER]"""
import sys, json, math, time
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "experiments"); cond, j = sys.argv[1], int(sys.argv[2]); f = sys.argv[3] if len(sys.argv) > 3 else "roll+mu"; sys.argv = sys.argv[:1]
if f.startswith("imm"): import step_11a_learn_opponents
import step_10b_learn as L, step_11f_residual as R
K = L.K; i = K.NAMES.index("beta"); L.LO = L.LO.copy(); L.LO[i] = -0.3; t0 = time.time()
D, D3, tr, va, te = L.load("B", cond, 350); v, on, r = L.learn(D, tr, va, f, j, 200, 0.08, 1); th = K.to_params(v, on)
ids = L.SPLIT["val"] + L.SPLIT["test"]; C = K.make_data(R.records("C", cond, ids), L.HS3, L.prepare); old = json.load(open(f"outputs/{'step3_opponents' if f.startswith('imm') else 'step3'}/B_{cond}/{f}_s{j}.json"))
e = lambda q, D, s: 1000 * np.nanmean(K.launch_rms(q, D, L.GEO, L.FILTERS[f][0], ids=s), 0)
print(f"{cond:9s} {f} start {j}: learning error {1000 * old['train_error']:.2f} -> {1000 * r['train_error']:.2f} mm; beta {old['numbers']['beta']:.3f} -> {th['beta']:.3f}, e_wall {old['numbers']['e_wall']:.3f} -> {th['e_wall']:.3f}, at a limit now: {r['at_bound']} | C, 150 development launches, 0.2/0.5/1.0 s: {np.round(e(old['numbers'], C, None), 1)} -> {np.round(e(th, C, None), 1)} mm | B validation {np.round(e(old['numbers'], D3, va), 1)} -> {np.round(e(th, D3, va), 1)}   ({time.time() - t0:.0f} s)", flush=True)
