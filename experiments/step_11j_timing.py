#!/usr/bin/env python3
"""Step 4: computing time per picture of every method, as it runs in the catch test: one update and one forecast 0.5 s ahead (one thread, laptop, nothing else running).
The filters are C++ cores called from Python, the networks run in PyTorch, constant velocity is plain numpy.  So the table compares these programs, not the best possible ones.
Usage: python3 experiments/step_11j_timing.py [--cond all_real] [--n 10]      Output: table; time per picture as median and 95 % percentile (microseconds)"""
import argparse, sys, time
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
ARGV, sys.argv = sys.argv[1:], sys.argv[:1]
import step_14a_catch as C, torch


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cond", default="all_real"); ap.add_argument("--n", type=int, default=10); a = ap.parse_args(ARGV); torch.set_num_threads(1); data = [C.launch(i, a.cond) for i in C.L.SPLIT["test"][:a.n]]
    print(f"{a.cond}, {a.n} launches; time per picture in microseconds (60 pictures per second leave 16 667)\n  method".ljust(24) + "update".rjust(18) + "forecast 0.5 s".rjust(18) + "both, 95 %".rjust(14))
    for m in ("cv", "roll+mu", "imm+mu", "slip+mu", "slip+mu+E", "knet", "gru", "res(roll+mu)", "res(slip+mu)"):
        U, F = [], []
        for raw, rec in data:
            e = C.estimator(m, "B", a.cond, raw)
            for t, xy, ok in zip(rec["t_capture"], rec["xy"], rec["valid"]):
                t0 = time.perf_counter(); e.update(float(t), xy, bool(ok)); t1 = time.perf_counter()
                if e.ready: e.forecast(0.5); F.append(time.perf_counter() - t1); U.append(t1 - t0)
        U, F = 1e6 * np.array(U), 1e6 * np.array(F); print(f"  {m:20s}{np.median(U):18.0f}{np.median(F):18.0f}{np.percentile(U + F, 95):14.0f}", flush=True)


if __name__ == "__main__": main()
