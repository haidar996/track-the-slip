#!/usr/bin/env python3
"""Step 7 (2026-12-24): how much of the catch test is luck of the camera noise, and how many draws of the noise does the final test need?
The same launches, planner settings and filters, only the camera noise is drawn again ("roll+mu~1" in step_14a_catch.py; draw 0 = the first catch test).
  python3 experiments/step_14c_catch_noise.py      share per draw; mean over the draws; how often a launch changes its result; chance that test 8 of the final test is confirmed"""
import sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]; sys.argv = sys.argv[:1]
import step_14a_catch as C, step_14b_catch_table as T
from step_10c_table import boot
COND, PAIR = "all_real", ("roll+mu", "slip+mu")


def chance(S, k, swap=0.0, N=3000):
    """Chance of p < 0.05 and p < 0.05 / 8 (one-sided) and an interval above zero in a new set of the same size.  New launch = a random old one with k of its draws (the same
    noise for both methods).  swap: in this share of the launches the two methods change places, so the true lead becomes (1 - 2 swap) times as large."""
    r = np.random.default_rng(7); n, L = S.shape[1:]; ok = np.zeros(2)
    for _ in range(N):
        j = r.integers(0, L, L); b = np.argsort(r.random((L, n)), 1)[:, :k]; d = (S[1].T[j[:, None], b] - S[0].T[j[:, None], b]).mean(1) * np.where(r.random(L) < swap, -1, 1); p = T.flip(d, k, sides=1); ok += np.array([p < 0.05, p < 0.05 / 8]) & (d[r.integers(0, L, (200, L))].mean(1).std() * 1.96 < d.mean())
    return 100 * ok / N


def main():
    ids = C.moving(COND); draws = [d for d in range(10) if all(C.results(f"B_{COND}_{m}" + (f"~{d}" if d else "")) for m in PAIR)]
    S = np.array([[[float(C.caught(q[i])) for i in ids] for d in draws for q in [{r["id"]: r for r in C.results(f"B_{COND}_{m}" + (f"~{d}" if d else ""))}]] for m in PAIR]); print(f"{COND}, {len(ids)} launches, lifted in motion")
    say = lambda x, y, k: f"{PAIR[0]} {100 * y.mean():.0f} %, {PAIR[1]} {100 * x.mean():.0f} %, difference " + "{:+.1f} [{:+.1f}, {:+.1f}]".format(*boot(100 * (x - y))) + f", better in {int((x > y + 1e-9).sum())}, worse in {int((y > x + 1e-9).sum())} launches, p = {T.flip(x - y, k):.1e}"
    for b, d in enumerate(draws): print(f"  draw {d}            {say(S[1, b], S[0, b], 1)}")
    for k in (3, len(draws)): print(f"  mean of draws 0-{k - 1} {say(S[1, :k].mean(0), S[0, :k].mean(0), k)}")
    for a, m in enumerate(PAIR): c = S[a].sum(0); print(f"  {m}: {int((c == len(draws)).sum())} launches always lifted, {int((c == 0).sum())} never, {int(((c > 0) & (c < len(draws))).sum())} sometimes")
    print(f"  chance to confirm test 8 with {len(ids)} new launches (at 0.05 | at 0.05 / 8, the hardest level of Holm's correction)")
    for name, swap in (("lead as large as here", 0.0), ("lead 2/3 as large", 1 / 6), ("lead half as large", 0.25)): print(f"    {name:24s}" + ", ".join("{} draw{}: {:.0f} % | {:.0f} %".format(k, "s" if k > 1 else " ", *chance(S, k, swap)) for k in (1, 2, 3)))


if __name__ == "__main__": main()
