#!/usr/bin/env python3
"""Step 4: KalmanNet trained longer.  With the 60 epochs of step_2a many runs had their best epoch at 59 or 60: the limit stopped them, not the validation error.  With
the C++ core (knet_cpp.py) time is no reason for this limit any more.  Same net, loss, optimiser, batches, seeds and selection on the validation launches; only the largest
number of epochs, the patience of the early stop and the learning rate can be set.
Usage: python3 experiments/step_11i_knet_long.py <A|B|C> <condition> <seed> [--epochs 400] [--patience 40] [--lr 0.001] [--tag long]
Output: outputs/knet_<tag>/<set>_<condition>_s<seed>.pt and .json (constants of the motion law, history, minutes)"""
import argparse, json, os, sys
from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
ap = argparse.ArgumentParser(); ap.add_argument("set"); ap.add_argument("cond"); ap.add_argument("seed", type=int); ap.add_argument("--epochs", type=int, default=400); ap.add_argument("--patience", type=int, default=40); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--tag", default="long"); a = ap.parse_args()
os.environ["PHYSICS"] = dict(A="matched", B="mismatch", C="sim_c")[a.set]; sys.argv = ["x", a.cond]
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
import step_2a_train_knet as T, knet_cpp
if __name__ == "__main__":
    out = root / "outputs" / f"knet_{a.tag}"; p = out / f"{a.set}_{a.cond}_s{a.seed}.pt"; tmp = out / "work" / p.stem; (tmp / "outputs").mkdir(parents=True, exist_ok=True)
    if p.exists(): sys.exit(f"exists: {p}")
    T.torch.set_num_threads(1); T.knet.run_batch = knet_cpp.run_batch; T.EPOCHS, T.PATIENCE, T.LR, T.root = a.epochs, a.patience, a.lr, tmp; r = T.train(a.cond, a.seed, False)
    p.with_suffix(".json").write_text(json.dumps(dict(r, set=a.set, epochs=a.epochs, patience=a.patience, lr=a.lr))); os.replace(tmp / "outputs" / r["weights"], p); print(f"{p.stem}, lr {a.lr:g}: validation {r['val_h05_mm']:.2f} mm at epoch {r['best_epoch']} of {r['epochs_run']}, {r['minutes']:.1f} min")
