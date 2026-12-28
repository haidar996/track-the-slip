"""Review 6: both catching tests and Fig. 6 again from the stored single results, with own statistics (nothing of the project is imported, no run is repeated).
Run from ball_estimation/: python3 -I -B experiments/review_6_2026-12-28/recompute_catch.py > logs/review6_recompute_catch.log"""
import json, glob, sys
import site; sys.path.insert(0, site.getusersitepackages()); import numpy as np
rows = lambda p: {r["id"]: r for f in sorted(glob.glob(p)) for r in json.load(open(f))["results"]}; caught = lambda r: bool(r["success"]) and r["attempts"] == 1 and r["speed_grasp"] >= 0.1


def exact(d3):
    """One-sided exact sign-flip test; d3 = difference per launch in thirds (integers).  Counting by a dictionary of sums."""
    P = {0: 1.0}
    for a in np.abs(d3[d3 != 0]):
        Q = {}
        for s, p in P.items():
            for t in (s + int(a), s - int(a)): Q[t] = Q.get(t, 0.0) + p / 2
        P = Q
    return sum(p for s, p in P.items() if s >= int(d3.sum()))


def boot(d, n=20000, seed=3): g = np.random.default_rng(seed); m = np.concatenate([d[g.integers(0, len(d), (1000, len(d)))].mean(1) for _ in range(n // 1000)]); return np.percentile(m, [2.5, 97.5])
def pair(name, A, B): d3 = np.rint(3 * (A - B)).astype(int); lo, hi = 100 * boot(A - B); print(f"  {name}: {100 * A.mean():.1f} against {100 * B.mean():.1f} %, {100 * (A - B).mean():+.1f} [{lo:+.1f}, {hi:+.1f}] points, better in {(d3 > 0).sum()}, worse in {(d3 < 0).sum()} launches, exact p = {exact(d3):.2g}")


T = rows("outputs/catch_mppi/final/true~0.??.json"); ids = [i for i in sorted(T) if caught(T[i])]; print(f"FIRST TEST: {len(T)} launches, {len(ids)} count"); M = {}
for m in ("slip+mu", "imm+mu", "roll+mu", "knet", "cv"):
    S = [rows(f"outputs/catch_mppi/final/{m}~{k}.??.json") for k in range(3)]; assert all(set(ids) <= set(s) for s in S), m; M[m] = np.mean([[caught(s[i]) for i in ids] for s in S], 0); print(f"  {m:8s} lifted rolling {100 * M[m].mean():.1f} %, lifted at all {100 * np.mean([[bool(s[i]['success']) for i in ids] for s in S]):.1f} %, time {np.mean([[s[i]['t_grasp'] if s[i]['success'] else 9.0 for i in ids] for s in S]):.2f} s")
pair("slip against rolling", M["slip+mu"], M["roll+mu"])
D = {m: [] for m in ("slip+mu", "roll+mu", "imm+mu")}; A = {m: [] for m in D}; n = 0; marks = set()
for s in range(1, 8):
    T = rows(f"outputs/catch_mppi_2/set{s}/perfect/true~0.??.json"); c = [i for i in sorted(T) if caught(T[i])]; assert len(T) == 500 and c == sorted(json.load(open(f"outputs/catch_mppi_2/set{s}/count.json"))); n += len(c); marks |= {json.load(open(f))["mark"] for f in glob.glob(f"outputs/catch_mppi_2/set{s}/*/*~?.??.json")}
    for m in D: S = [rows(f"outputs/catch_mppi_2/set{s}/runs/{m}~{k}.??.json") for k in range(3)]; D[m].append(np.mean([[caught(q[i]) for i in c] for q in S], 0)); A[m].append(np.mean([[bool(q[i]["success"]) for i in c] for q in S], 0))
D, A = ({m: np.concatenate(v) for m, v in X.items()} for X in (D, A)); print(f"SECOND TEST: 3500 launches, {n} count, fingerprints of planner and adapter in all files: {len(marks)}"); pair("slip against rolling", D["slip+mu"], D["roll+mu"]); pair("slip against IMM", D["slip+mu"], D["imm+mu"]); pair("lifted at all, slip against rolling", A["slip+mu"], A["roll+mu"])
print("FIG. 6 (slip+mu minus roll+mu, 0.5 s, every filter learned in the same version)"); best = lambda s, c, f: np.array(min((json.load(open(p)) for p in sorted(glob.glob(f"outputs/step3_factors/F_{s}_{c}/{f}_s*.json"))), key=lambda r: r["train_error"])["test_mm"], float)[:, 1]
for s in ("none", "only_slip", "only_wall", "only_small", "only_memory", "no_memory", "no_slip", "no_wall", "no_small", "all"):
    t = []
    for c in ("ideal", "all_real"): d = best(s, c, "slip+mu") - best(s, c, "roll+mu"); d = d[np.isfinite(d)]; t.append(f"{c} {d.mean():+.1f} [{boot(d)[0]:+.1f}, {boot(d)[1]:+.1f}]")
    print(f"  {s:12s}", "; ".join(t))
