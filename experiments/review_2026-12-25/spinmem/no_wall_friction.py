"""Does the lower limit of the wall friction (mu_w = 0.01) hold back the filter that forgets the spin?

In 13 of 15 learning runs this filter ends at the limit: it wants a wall without friction.  Here mu_w is set to 0 (no wall friction at all), and also to 0.02, 0.05 and 0.2,
with all other learned numbers unchanged.  If 0 is hardly better than 0.01 in the LEARNING error, the limit costs nothing.
Usage (from ball_estimation/):  no_wall_friction.py COND"""
import sys, json
import numpy as np
from pathlib import Path
S = "experiments/review_2026-12-25/spinmem"; sys.path.insert(0, S); import slipkf as K; assert "spinmem" in K.__file__
A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = ["experiments", "."]
import step_10b_learn as L
c = A[0]; D, D3, tr, va, te = L.load("B", c, 350); C = K.make_data([L.apply_condition(L.CAM, np.load(f"outputs/{L.SETS['C']}/launch_{i:04d}.npz"), L.CONDITIONS[c], 1000 + i) for i in L.SPLIT["val"] + L.SPLIT["test"]], L.HS3, L.prepare)
q = min((json.loads(Path(f"{S}/numbers/forget_{c}_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_error"]); n = q["numbers"]
row = [f"mu_w {m if isinstance(m, str) else '%.2f' % m}: learning {1000 * np.nanmean(K.launch_rms(n | dict(mu_w=n['mu_w'] if isinstance(m, str) else m), D, L.GEO, True, ids=tr, threads=1)[:, 0]):.2f}, C {1000 * np.nanmean(K.launch_rms(n | dict(mu_w=n['mu_w'] if isinstance(m, str) else m), C, L.GEO, True, threads=1)[:, 1]):.2f}" for m in ("as learned", 0.0, 0.02, 0.05, 0.2)]
print(f"{c} (file {1000 * q['train_error']:.2f}): " + " | ".join(row), flush=True)
