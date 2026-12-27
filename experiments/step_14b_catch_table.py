#!/usr/bin/env python3
"""Step 7: table of the catch test (files of step_14a_catch.py).  Written before any method was run, so that the analysis does not depend on the results.

Test launches: those in which perfect knowledge lifts a ball that still moves (step_14a_catch.moving).  Main number: share of them in which the method lifts the ball
out of its motion.  Differences are paired per launch against the reference (default roll+mu): 95 % bootstrap interval over launches and exact test (flip, two-sided).
Changed on 2026-12-24: with camera noise every method runs three times per launch, each time with new noise (before: once; new noise changed the share of roll+mu from
14 to 19 %, step_14c_catch_noise.py).  Networks: seed k with draw k.  Without noise: one run, networks three seeds.
  python3 experiments/step_14b_catch_table.py [--conds all_real,ideal] [--ref roll+mu] [--data dev|dry|final]
  python3 experiments/step_14b_catch_table.py --runs        only the names of the 21 runs of the final test (for xargs: docs/protocol_v2.md, section 6)
Added after the first results, only to explain them:
  --more                 what happens in the launches of the test; the slip filter against every other method; methods with their own errors made smaller or larger
  --tags start,careful   roll+mu and slip+mu with other planner settings (step_14a_catch.py --tag ... --set ...); the launches of the test are chosen again with these settings"""
import argparse, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
ARGV, sys.argv = sys.argv[1:], sys.argv[:1]
import step_14a_catch as C
from step_10c_table import boot
METHODS = {"constant velocity": ["cv"], "roll+mu": ["roll+mu"], "roll+mu+E": ["roll+mu+E"], "imm+mu": ["imm+mu"], "KalmanNet": ["knet", "knet#1", "knet#2"], "res(roll+mu)": [f"res(roll+mu)#{k}" for k in (0, 1, 2)],
           "slip+mu": ["slip+mu"], "res(slip+mu)": [f"res(slip+mu)#{k}" for k in (0, 1, 2)], "artificial estimator": ["synthetic"]}


def runs(cond):
    """{method: its runs in this condition}, "name~k" = draw k of the camera noise."""
    return METHODS if cond == "ideal" else {n: f if n == "artificial estimator" else [m + (f"~{k}" if k else "") for k, m in enumerate(f if len(f) == 3 else 3 * f)] for n, f in METHODS.items()}


def flip(d, k, sides=2):
    """Exact sign-flip test of the paired differences d (one per launch, in steps of 1/k, k = runs per method).  H0: in every launch the two methods could be swapped.
    With one run per method this is McNemar's exact test.  sides=1: only differences above zero count."""
    a = np.rint(k * np.abs(d)).astype(int); a = a[a > 0]; n, s = int(a.sum()), int(np.rint(k * np.sum(d))); P = np.zeros(2 * n + 1); P[n] = 1.0      # distribution of the sum of +-a
    for x in a: Q = np.zeros_like(P); Q[x:] += P[:-x]; Q[:-x] += P[x:]; P = Q / 2
    up, down = P[n + s:].sum(), P[:n + s + 1].sum(); return float(min(1.0, up if sides == 1 else 2 * min(up, down)))


def table(cond, ref):
    T = {r["id"]: r for r in C.results(f"true_{cond}")}; ids = [i for i in T if C.caught(T[i])]; v = np.array([T[i]["ball_speed"] for i in ids])
    if not ids: print(f"{cond}: no reference runs"); return
    print(f"\n{cond}: {len(T)} launches; in {len(ids)} of them perfect knowledge lifts a moving ball (ball speed {np.percentile(v, 5):.1f} / {np.median(v):.1f} / {np.percentile(v, 95):.1f} m/s = 5 / 50 / 95 %)")
    R = {}
    for name, files in runs(cond).items():
        S = [{r["id"]: r for r in C.results(f"B_{cond}_{m}")} for m in files]
        if all(set(ids) <= set(s) for s in S): R[name] = S
    f = lambda name, g: np.mean([[float(g(s[i])) for i in ids] for s in R[name]], 0); got = {n: f(n, C.caught) for n in R}
    print("  method".ljust(24) + "lifted in motion".rjust(18) + "  < 0.5  0.5-1  > 1 m/s" + "   lifted at all   no attempt   median error at the moment of closing: along / across (mm)")
    for n in R:
        A = [r for s in R[n] for i, r in s.items() if i in set(ids) and r["attempt"] and r["ball_speed"] >= C.V_MIN]; cl = [100 * got[n][q].mean() for q in (v < .5, (v >= .5) & (v < 1), v >= 1)]
        print(f"  {n:22s}{100 * got[n].mean():16.0f} %" + "".join(f"{x:7.0f}" for x in cl) + f"{100 * f(n, lambda r: r['lifted']).mean():15.0f} %{100 * f(n, lambda r: not r['attempt']).mean():11.0f} %" + (f"{np.median([abs(r['along_mm']) for r in A]):14.1f} / {np.median([abs(r['across_mm']) for r in A]):.1f}" if A else ""))
    if ref not in R: return
    print(f"  difference to {ref} in the share lifted in motion (percentage points) [95 % interval]")
    for n in R:
        if n == ref: continue
        d = got[n] - got[ref]; b = 100 * np.array(boot(d)); print(f"    {n:22s}{b[0]:+6.1f} [{b[1]:+.1f}, {b[2]:+.1f}]   better in {int((d > 1e-9).sum())}, worse in {int((d < -1e-9).sum())} launches, p = {flip(d, max(len(R[n]), len(R[ref]))):.2g}")


SCALE = ("0", "0.25", "0.5", "0.75", "1", "1.5", "2")


def read(cond, methods=None):
    """Launches of the test and the results of all methods that have them: {method: [one dictionary per seed]}."""
    ids = [r["id"] for r in C.results(f"true_{cond}") if C.caught(r)]; R = {n: [{r["id"]: r for r in C.results(f"B_{cond}_{m}")} for m in files] for n, files in (methods or runs(cond)).items()}; return ids, {n: S for n, S in R.items() if all(set(ids) <= set(s) for s in S)}


def scaled(cond, m, x, ids):
    """Share (%) of the launches ids that method m lifts in motion with its own errors times x (text: "0", "0.25", ...), mean of the draws of the noise; number of draws."""
    name = f"true_{cond}" if x == "0" else f"B_{cond}_{m}" + ("" if x == "1" else f"@{x}"); Q = [q for k in range(1 if x == "0" else 3) if set(ids) <= set(q := {r["id"]: r for r in C.results(name + (f"~{k}" if k else ""))})]
    return (100 * np.mean([[C.caught(q[i]) for i in ids] for q in Q]) if Q else None), len(Q)


def more(cond):
    ids, R = read(cond); mean = lambda S, g: 100 * np.mean([[float(g(s[i])) for i in ids] for s in S]); rest = lambda r: r["attempt"] and r["ball_speed"] < C.V_MIN; got = {n: np.mean([[float(C.caught(s[i])) for i in ids] for s in S], 0) for n, S in R.items()}
    if not ids: return
    print(f"\n{cond}: what happens in the {len(ids)} launches of the test (%), and the median number of pictures lost behind the arm\n" + "  method".ljust(24) + " in motion: lifted, missed    at rest: lifted, missed    no attempt    lost pictures")
    for n, S in R.items(): print(f"  {n:22s}{mean(S, C.caught):17.0f}{mean(S, lambda r: r['attempt'] and not rest(r) and not r['lifted']):8.0f}{mean(S, lambda r: rest(r) and r['lifted']):19.0f}{mean(S, lambda r: rest(r) and not r['lifted']):8.0f}{mean(S, lambda r: not r['attempt']):14.0f}{np.median([s[i]['lost_pictures'] for s in S for i in ids if s[i]['attempt']]):15.0f}")
    if "slip+mu" in R:
        print("  slip+mu against every other method (percentage points) [95 % interval]")
        for n in R:
            if n != "slip+mu": b = 100 * np.array(boot(got["slip+mu"] - got[n])); print(f"    - {n:22s}{b[0]:+6.1f} [{b[1]:+.1f}, {b[2]:+.1f}]")
    rows = []
    for m in ("roll+mu", "slip+mu", "synthetic"):
        rows.append(f"    {m:22s}" + "".join(f"{v:7.0f}" if (v := scaled(cond, m, x, ids)[0]) is not None else "      -" for x in SCALE) + f"   {scaled(cond, m, '0.5', ids)[1]} draws of the noise")
    print("  own errors of the method times a factor (0 = perfect knowledge, 1 = the method): lifted in motion (%)\n" + "    factor".ljust(26) + "".join(f"{x:>7s}" for x in SCALE) + "\n" + "\n".join(rows))


def settings(cond, tags):
    """The comparison of roll+mu and slip+mu with other planner settings: first draw of the noise, and mean of three draws."""
    for tag in ("", *tags):
        for k in (1, 3):
            C.TAG = tag; ids, R = read(cond, {m: runs(cond)[m][:k] for m in ("roll+mu", "slip+mu")})
            if len(R) == 2 and ids: a, b = (np.mean([[float(C.caught(s[i])) for i in ids] for s in R[m]], 0) for m in ("roll+mu", "slip+mu")); d = 100 * np.array(boot(b - a)); print(f"  {tag or 'chosen settings':18s}{len(ids):4d} launches, {k} draw{'s' if k > 1 else ' '}: roll+mu {100 * a.mean():.0f} %, slip+mu {100 * b.mean():.0f} %, difference {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}], better in {int((b > a + 1e-9).sum())}, worse in {int((a > b + 1e-9).sum())} launches, p = {flip(b - a, k):.2g}")
    C.TAG = ""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--conds", default="all_real,ideal"); ap.add_argument("--ref", default="roll+mu"); ap.add_argument("--more", action="store_true"); ap.add_argument("--tags", default=""); ap.add_argument("--runs", action="store_true"); ap.add_argument("--data", default="dev"); a = ap.parse_args(ARGV); C.NAME = a.data
    if a.runs: print("\n".join(f for n, F in runs("all_real").items() if n not in ("roll+mu+E", "artificial estimator") for f in F)); sys.exit()
    for c in a.conds.split(","):
        table(c, a.ref)
        if a.more: more(c)
        if a.tags: settings(c, a.tags.split(","))
