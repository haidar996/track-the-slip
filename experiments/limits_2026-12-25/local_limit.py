"""The 95 % limit of the forecast, calibrated in the place where it is used (idea of conformal prediction: a few recordings from the same place).
Stored errors of coverage.py (75 launches of C and of D for each camera; the filter and its noise numbers come from B).  One factor for each forecast time.
B only = factor from simulator B (as in the paper) | n local = factor from n random launches of the new place | B + n = both together (every local launch counts as K launches of B, K = 5).  Tested on the OTHER launches of the place; 300 random draws.
Printed: share of the errors inside the limit (honest = 95): mean over cameras, forecast times and draws, and the range that holds 90 % of the draws."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
O = Path(__file__).resolve().parents[2] / "outputs/limits/coverage"; LIM = 5.991; rng = np.random.default_rng(0); CO = ("ideal", "noise", "all_real", "all_plane", "dropout_silent_noisy")
def wq(x, w, q=.95): o = np.argsort(x); c = np.cumsum(w[o]); return x[o][np.searchsorted(c, q * c[-1])]
for f in ("slip+mu", "roll+mu", "imm+mu"):
    print(f"\n{f}")
    for s in "CD":
        res = {}
        for c in CO:
            z = np.load(O / f"{f}_{c}.npz")
            for j in range(3):
                b, x = (z[k][z[k][:, 1] == j] for k in ("B", s)); ids = np.unique(x[:, 0]); fb = np.quantile(b[:, 3], .95); res.setdefault("B only", []).append(100 * np.mean(x[:, 3] < fb))
                for n in (5, 10, 25):
                    for _ in range(300):
                        a = np.isin(x[:, 0], rng.choice(ids, n, replace=False)); t = x[~a, 3]; res.setdefault(f"{n} local", []).append(100 * np.mean(t < np.quantile(x[a, 3], .95))); res.setdefault(f"B + {n}", []).append(100 * np.mean(t < wq(np.r_[b[:, 3], x[a, 3]], np.r_[np.ones(len(b)), 5 * np.ones(a.sum())])))
        print(f"   {s}: " + " | ".join(f"{k} {np.mean(v):.1f} ({np.quantile(v, .05):.0f} to {np.quantile(v, .95):.0f}), wrong by {np.mean(np.abs(np.array(v) - 95)):.1f}" for k, v in res.items()))
