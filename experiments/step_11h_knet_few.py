#!/usr/bin/env python3
"""Step 5: KalmanNet with few training launches (25 / 50 / 100), for the table of step_12c_few_launches.py.  The training of step_11i on B (at most 400 epochs, patience 40, for
350 launches), with the same 5 random subsets as the residual learner; as many training steps as with 350 launches.  Two helps for the network: the epoch is picked on the 75 validation launches, and the two constants of its
motion law (deceleration, restitution) come from all 350 launches.
Usage: PHYSICS=mismatch python3 experiments/step_11h_knet_few.py <n> <subset> [condition]      Output: outputs/step5_knet/n<n>_s<subset>/knet_<condition>.pt, <condition>.json"""
import json, math, os, sys
from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ["PHYSICS"] = "mismatch"; n, j = int(sys.argv[1]), int(sys.argv[2]); cond = sys.argv[3] if len(sys.argv) > 3 else "all_real"; sys.argv = ["x", cond]
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
import step_2a_train_knet as T, knet_cpp, step_10b_learn as L
T.torch.set_num_threads(1); T.knet.run_batch = knet_cpp.run_batch
if __name__ == "__main__":
    ids = [int(i) for i in np.random.default_rng([L.SEED, 9, j]).permutation(L.SPLIT["train"])[:n]]; f = 11 / math.ceil(n / 32); T.SPLIT = dict(T.SPLIT, train=ids); T.EPOCHS, T.PATIENCE = round(400 * f), round(40 * f)
    out = root / "outputs" / "step5_knet" / f"n{n}_s{j}"; (out / "outputs").mkdir(parents=True, exist_ok=True); T.root = out; r = T.train(cond, j, False)
    p = out / "outputs" / f"knet_{cond}_mismatch{f'_s{j}' if j else ''}.pt"; os.replace(p, out / f"knet_{cond}.pt"); (out / f"{cond}.json").write_text(json.dumps(dict(r, few=n, subset=j, launches=ids))); print(f"n {n}, subset {j}: validation {r['val_h05_mm']:.1f} mm, epoch {r['best_epoch']} of {r['epochs_run']}, {r['minutes']:.1f} min")
