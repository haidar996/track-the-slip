#!/usr/bin/env python3
"""Step 4: tables from the files of step_11e_evaluate_all.py.  For methods with 3 seeds the error of a launch is the mean over the seeds.
Differences are paired per launch against the reference method (default slip+mu); 95 % percentile bootstrap over launches (as in step_10c_table.py).
  python3 experiments/step_11g_table.py B_C C_C [--part test] [--ref slip+mu] [--h 0.5]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "experiments"))
from step_10c_table import boot, CONDS
ORDER = ["cv", "imm", "imm+mu", "roll", "roll+E", "roll+mu", "roll+mu+E", "slip", "slip+E", "slip+mu", "slip+mu+E", "gru", "gru+1500", "knet60", "knet", "res(roll+mu)", "res(slip+mu)"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("pairs", nargs="+"); ap.add_argument("--part", default="test"); ap.add_argument("--ref", default="slip+mu"); ap.add_argument("--h", type=float, default=0.5); a = ap.parse_args(); j = [0.2, 0.5, 1.0].index(a.h)
    for pair in a.pairs:
        p = root / "outputs" / "step4" / f"{pair}_{a.part}.json"
        if not p.exists(): print(f"{pair}: no file"); continue
        J = json.loads(p.read_text())["conditions"]; have = [c for c in CONDS if c in J]; M = [m for m in ORDER if any(m in J[c] for c in have)]; E = {(c, m): np.array(J[c][m], float) for c in have for m in M if m in J[c]}
        print(f"\nLearned on {pair[0]}, tested on {pair[2]} ({'development-test' if a.part == 'test' else 'validation'} launches): mean error in mm, h0.5 (h0.2 / h1.0); +- = spread of the 3 seeds (standard deviation)")
        print("  " + "method".ljust(13) + "".join(c[:20].rjust(27) for c in have))
        for m in M:
            row = ""
            for c in have:
                if (c, m) not in E: row += "-".rjust(27); continue
                x = np.nanmean(E[c, m], 1); s = f"+-{x[:, 1].std(ddof=1):.1f}" if len(x) > 1 else ""; x = x.mean(0); row += f"{x[1]:.1f}{s} ({x[0]:.1f} / {x[2]:.1f})".rjust(27)
            print("  " + m.ljust(13) + row)
        print(f"  Difference to {a.ref} at {a.h} s in mm [95 % interval]; + = worse than {a.ref}")
        for m in M:
            if m == a.ref: continue
            row = ""
            for c in have:
                if (c, m) not in E or (c, a.ref) not in E: row += "-".rjust(27); continue
                d = np.nanmean(E[c, m], 0)[:, j] - np.nanmean(E[c, a.ref], 0)[:, j]; b = boot(d); row += f"{b[0]:+.1f} [{b[1]:+.1f}, {b[2]:+.1f}]".rjust(27)
            print("  " + m.ljust(13) + row)


if __name__ == "__main__": main()
