#!/usr/bin/env python3
"""Step 4: KalmanNet training on simulator C (15 runs: five camera conditions, three seeds).  This is experiments/step_2a_train_knet.py unchanged (same net, loss,
optimiser, epochs, early stop, seeds, checkpoints); only the batch function is the C++ version knet_cpp.py: same loss and gradient (largest differences measured on
2026-12-24: 1e-13 mm and 1e-16), about 100 times faster.  A December run repeated with it: logs/check_knet_cpp_repeat_ideal_s1.log.
Usage: PHYSICS=sim_c python3 experiments/step_11d_train_knet_fast.py <condition> --seed S      Output: outputs/knet_<condition>_sim_c[_s<seed>].pt"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
import step_2a_train_knet as T, knet_cpp
T.torch.set_num_threads(1); T.knet.run_batch = knet_cpp.run_batch
if __name__ == "__main__": T.main()
