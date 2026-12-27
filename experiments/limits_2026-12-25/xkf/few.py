"""How well does the extended filter learn from few hits?  Check before the lock of the test on another event (docs/limits_test_design_draft.md, section 5).  Only OLD hits.
One match is left out.  10, 20 or 40 useful hits of the other matches: exactly the draws of learning_curve.py (same seeds, 3 draws, smaller sets inside the larger ones), so its numbers for `ours` and `rolling` can be compared directly.
As planned for the new event, both filters here also learn on free balls that still slide, in the natural ratio (19 for 90 useful hits: 2, 4 or 8, drawn with an own seed).
  few.py learn PART OF_PARTS        few.py table"""
import sys, json, glob, time; A = sys.argv[1:]; sys.argv = sys.argv[:1]
import learn as X
import numpy as np
from real_data import build, GEO
from real_learn import interval
K, S10, R = X.K, X.S10, X.R; OUT = X.OUT / "few"; OUT.mkdir(parents=True, exist_ok=True); SIZES, DRAWS, V = (10, 20, 40), 3, ("roll+hop", "hop+bank+freeze")
H, good = X.data("free"); m = np.array([h["match"] for h in H]); N = int(good.sum()); names = sorted(set(m[:N])); S10.GEO = GEO


def learn(part, of):
    D, D3 = build(H, (0.5,))[0], build(H, X.HS)[0]; D["cam"] = D3["cam"] = X.cams(H); t0 = time.time()
    for i, r in [(i, r) for r in range(DRAWS) for i in range(len(names))][part::of]:
        te = np.flatnonzero(m == names[i]); order = np.random.default_rng([20261225, i, r]).permutation(np.setdiff1d(np.arange(N), te)); slide = np.random.default_rng([20261226, i, r]).permutation(np.setdiff1d(np.arange(N, len(H)), te))
        for n in SIZES:
            f0 = OUT / f"fold{i}_draw{r}_n{n}.json"
            if f0.exists(): continue
            tr = np.sort(np.r_[order[:n], slide[:round(n * (len(H) - N) / N)]]); S10.BATCH = len(tr); res = {}
            for v in V:
                f = X.switch(v); best = None
                for j in range(3):
                    x, on, q = S10.learn(D, tr, tr, f, j, 200, 0.08, 1); th = K.to_params(x, on)
                    if best is None or q["train_error"] < best[0]: best = q["train_error"], th
                res[v] = dict(train_mm=1000 * best[0], numbers={k: float(y) for k, y in best[1].items()}, error_mm=(1000 * K.launch_rms(best[1], D3, GEO, f.startswith("slip"), ids=te, threads=1)).tolist())
            p = f0.with_suffix(".part"); p.write_text(json.dumps(dict(fold=i, draw=r, n=n, train=tr.tolist(), test=te.tolist(), **res))); p.replace(f0); print(f"fold {i} draw {r} n {n}: " + ", ".join(f"{v} {np.nanmean(np.array(res[v]['error_mm'])[:, 1]):.1f}" for v in V) + f"  ({time.time() - t0:.0f} s)", flush=True)


def table():
    import os
    E = {(n, v): np.full((DRAWS, len(H)), np.nan) for n in SIZES for v in V + ("roll+mu", "slip+mu")}
    for p in glob.glob(str(OUT / "fold*.json")):
        q = json.loads(open(p).read()); o = R / "outputs/limits/curve" / os.path.basename(p); w = json.loads(o.read_text())
        assert set(w["train"]) == {k for k in q["train"] if k < N} and w["test"] == [k for k in q["test"] if k < N], "other hits than in learning_curve.py"
        for v in V: E[q["n"], v][q["draw"], q["test"]] = np.array(q[v]["error_mm"], float)[:, 1]
        for v in ("roll+mu", "slip+mu"): E[q["n"], v][q["draw"], w["test"]] = np.array(w[v]["error_mm"], float)[:, 1]
    print(f"{len(glob.glob(str(OUT / 'fold*.json')))} of {len(names) * DRAWS * len(SIZES)} parts. Error 0.5 s ahead (mm), left-out matches, mean of 3 draws (each draw); {N} useful hits, {len(H) - N} sliding balls")
    for g, w in (("useful hits", good), ("sliding balls", ~good)):
        for n in SIZES:
            for a, b in ((("hop+bank+freeze", "slip+mu"), ("hop+bank+freeze", "roll+hop")) if g[0] == "u" else (("hop+bank+freeze", "roll+hop"),)):
                x, y = (np.nanmean(E[n, k][:, w], 0) for k in (a, b)); d = x - y; o = np.isfinite(d); lo, hi = interval(d[o], m[w][o]); each = lambda k: "/".join(f"{z:.0f}" for z in np.nanmean(E[n, k][:, w], 1)); print(f"{g:14s} n {n:3d}: {a} {np.nanmean(x):6.1f} ({each(a)})   {b} {np.nanmean(y):6.1f} ({each(b)})   difference {d[o].mean():+6.1f} [{lo:+.1f}, {hi:+.1f}], better in {(d[o] < 0).sum()} of {o.sum()}")


learn(int(A[1]), int(A[2])) if A[0] == "learn" else table()
