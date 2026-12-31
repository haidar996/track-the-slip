"""The numbers of both catching tests, before and after the correction, calculated again from outputs/corrected_catching/single_runs.csv alone.
Own bootstrap over the launches and own sign-flip test; no program of the tests is used.  The means must agree with result.json, the limits of the intervals nearly (other random numbers).
Runs from the public repository alone:  python3 -B experiments/corrected_catching_2026-12-31/from_single_runs.py          (about one second)"""
import csv, json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[2] / "outputs/corrected_catching"; R = list(csv.DictReader(open(D / "single_runs.csv"))); J = json.loads((D / "result.json").read_text()); rng = np.random.default_rng(12345); assert len(R) == 4500
NAME = {"slip+mu": "slip filter", "roll+mu": "rolling filter", "imm+mu": "IMM"}
VALUE = {"motion": lambda r, w: 100 * int(r[w + "_caught_rolling"]), "lifted": lambda r, w: 100 * int(r[w + "_lifted"]), "time": lambda r, w: float(r[w + "_t_grasp"]) if int(r[w + "_lifted"]) else 9.0}          # lifted while rolling (%), lifted at all (%), time until the grasp (never = 9 s)
far = [0.0, 0.0]
for test in ("first", "second"):
    S = [r for r in R if (r["set"] == "first") == (test == "first")]; keys = sorted({(r["set"], r["launch"]) for r in S}); at = {k: i for i, k in enumerate(keys)}; n = len(keys); draw = rng.integers(0, n, (10000, n)); flip = rng.choice((-1.0, 1.0), (20000, n)); print(f"\n{test} test, {n} launches, three noise draws")
    for w in ("tested", "corrected"):
        M = {(m, g): np.zeros(n) for m in NAME for g in VALUE}          # one value per launch: the mean of its three draws
        for r in S:
            for g, f in VALUE.items(): M[r["method"], g][at[r["set"], r["launch"]]] += f(r, w) / 3
        print(f"  {w:9s} lifted while rolling: " + ", ".join(f"{NAME[m]} {M[m, 'motion'].mean():.1f} %" for m in NAME))
        for a, b, g in (("slip+mu", "roll+mu", "motion"), ("slip+mu", "roll+mu", "lifted"), ("slip+mu", "roll+mu", "time"), ("slip+mu", "imm+mu", "motion")):
            d = M[a, g] - M[b, g]; low, high = np.percentile(d[draw].mean(1), [2.5, 97.5]); s = -d if g == "time" else d; p = (1 + int((flip @ s >= s.sum() - 1e-9).sum())) / 20001; q = J[test]["comparisons"][f"{a} - {b}, {g}"][w]; k = 100 if g == "time" else 1
            far = [max(far[0], k * abs(d.mean() - q["difference"])), max(far[1], k * abs(low - q["low"]), k * abs(high - q["high"]))]; print(f"      slip filter minus {NAME[b]}, {g:6s} {d.mean():+6.2f} [{low:+6.2f}, {high:+6.2f}]   p = {p:.2g}{' (the smallest possible value here)' if p < 5.1e-5 else ''}")
print(f"\nlargest difference to result.json (points, or hundredths of a second): means {far[0]:.1e}, limits of the intervals {far[1]:.1f}"); assert far[0] < 0.06 and far[1] < 1.5
