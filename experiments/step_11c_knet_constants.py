#!/usr/bin/env python3
"""Step 4: deceleration c and restitution E of KalmanNet's prediction model for simulator C.  Same grid, noise values, launches (350 training) and
criterion (0.5 s error, ideal camera) as experiments/step_0k_fit_constants_train.py, but with the fast core: the rolling law with k = beta = 0, c_t = 1 and one
restitution is the model of ekf19b.  Check: on B it must give the values found by step_0k (outputs/fit_constants_train_mismatch.json).
Output: outputs/ekf_tuning_val_sim_c.json (only the entries that step_2a_train_knet.py reads).   Usage: python3 experiments/step_11c_knet_constants.py"""
import itertools, json, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
import step_10b_learn as L
from step_10d_transfer import data
K = L.K; N = json.loads((root / "outputs/ekf_tuning_val.json").read_text())["best"]["ekf"]["ideal"]; CS, ES = [round(0.2 + 0.1 * k, 2) for k in range(15)], [round(0.30 + 0.05 * k, 2) for k in range(14)]; res = {}
for s in "BC":
    D = data(s, "ideal", "train"); g = {(c, e): 1000 * np.nanmean(K.launch_rms(dict(sigma=N["sigma"], q=N["q"], a0=c, e_wall=e, e_arm=e, c_t=1.0), D, L.GEO, False, threads=4)[:, 1]) for c, e in itertools.product(CS, ES)}
    c, e = min(g, key=g.get); res[s] = c, e; edge = c in (CS[0], CS[-1]) or e in (ES[0], ES[-1]); near = sorted(g.items(), key=lambda x: x[1])[:4]
    print(f"{s}: c {c}, E {e}, error {g[c, e]:.2f} mm{' ON THE EDGE OF THE GRID' if edge else ''}; next best {[(k, round(v, 2)) for k, v in near[1:]]}")
old = json.loads((root / "outputs/fit_constants_train_mismatch.json").read_text()); print(f"step_0k on B: c {old['c']}, E {old['E']}, error {old['per_condition']['ideal']['launch_mean_h05_mm']:.2f} mm")
assert res["B"] == (old["c"], old["E"]), "the fast fit does not reproduce step_0k on B"
c, e = res["C"]; p = root / "outputs" / "ekf_tuning_val_sim_c.json"
p.write_text(json.dumps(dict(physics="sim_c", source="experiments/step_11c_knet_constants.py (grid of step_0k, fast core)", best=dict(ekf_fit={k: dict(c=c, E=e) for k in L.CONDS})), indent=1)); print("saved", p.name)
