#!/usr/bin/env python3
"""Step 4: learn the opponents of immkf.py (cv, imm, imm+mu) with exactly the procedure of step_10b_learn.py: same launches, batches, starts, number of
steps, step sizes and goal; only the filter is another one.  Output: outputs/step3_opponents/<set>_<condition>/<filter>_s<start>.json
  python3 experiments/step_11a_learn_opponents.py --sets B,C,A --tag opponents --minutes 110"""
import math, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
import immkf as I, step_10b_learn as L
L.K = I; L.FILTERS = {"cv": (True, False, False), "imm": (False, False, False), "imm+mu": (False, True, False)}
L.LO, L.HI = (np.array([math.log(v[i]) if v[0] else v[i] for v in I.SPEC.values()]) for i in (2, 3))
L.SCALE = np.array([1.0 if v[0] else dict(k=0.17, beta=0.05, c_t=0.27, s_m=0.33, p0=0.33, p_b=0.33).get(k, 0.26) for k, v in I.SPEC.items()])
if __name__ == "__main__":
    if "--filters" not in sys.argv: sys.argv += ["--filters", "cv,imm,imm+mu"]
    if "--tag" not in sys.argv: sys.argv += ["--tag", "opponents"]
    L.main()
