#!/usr/bin/env python3
"""Step 4: does the main result depend on the draw of the camera noise?  The same launches and filters (learned on B), the noise is drawn again (seed 1000 + 20000 draw + launch;
draw 0 = the result in step4_results.md).  Mean error 0.5 s ahead in mm, difference with 95 % bootstrap interval over launches.
  python3 experiments/step_11k_noise_draws.py [number of draws, default 6]"""
import json, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]; N, sys.argv = int((sys.argv[1:] or [6])[0]), sys.argv[:1]
import step_10b_learn as L, step_11e_evaluate_all as EV
from step_10c_table import boot
M = ["roll+mu", "slip+mu", "imm+mu"]


def records(s, c, ids, draw): return [L.apply_condition(L.CAM, np.load(root / "outputs" / L.SETS[s] / f"launch_{i:04d}.npz"), L.CONDITIONS[c], 1000 + 20000 * draw + i) for i in ids]


for s, c in (("C", "all_real"), ("C", "noise"), ("C", "dropout_silent_noisy"), ("B", "all_real")):
    ids = EV.test_ids(s, "test"); R = []; say = lambda e: "  ".join(f"{m} {np.nanmean(e[m]):5.1f}" for m in M) + "   slip+mu - roll+mu {:+.1f} [{:+.1f}, {:+.1f}]".format(*boot((e["slip+mu"] - e["roll+mu"])[np.isfinite(e["slip+mu"])]))
    old = json.loads((root / f"outputs/step4/B_{s}_test.json").read_text())["conditions"][c]; print(f"learned on B, tested on {s}, {c}")
    for d in range(N):
        E = EV.evaluate("B", c, records(s, c, ids, d), M); R.append({m: np.nanmean(np.array(E[m], float), 0)[:, 1] for m in M})
        if d == 0: assert all(np.nanmax(np.abs(R[0][m] - np.nanmean(np.array(old[m], float), 0)[:, 1])) < 1e-6 for m in M), "draw 0 must repeat the stored result"
        print(f"  draw {d}       {say(R[-1])}", flush=True)
    print(f"  mean of {N}    {say({m: np.mean([e[m] for e in R], 0) for m in M})}")
