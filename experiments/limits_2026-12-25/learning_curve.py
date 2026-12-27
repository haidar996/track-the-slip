"""How many real wall hits does the filter need to learn its constants?  Only the 90 OLD hits.
One match is left out for the test, as before. From the hits of the other matches, 10, 20 or 40 are drawn at random (3 draws, the smaller sets are parts of the larger ones), and both filters learn on them:
same learning program, 200 steps, 3 starts, the start with the smallest learning error counts.  The case "all other matches" (about 79 hits) is the stored result of real_learn.py.
  learning_curve.py learn PART OF_PARTS        learning_curve.py table"""
import sys, json, glob, time; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[2]; A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = [str(R / "experiments" / "real_ball"), str(R / "experiments"), str(R)]
import numpy as np
from real_data import load_hits, build, GEO
import slipkf as K, step_10b_learn as S10
from real_learn import folds, interval
S10.GEO = GEO; OUT = R / "outputs" / "limits" / "curve"; SIZES, DRAWS, FILTERS = (10, 20, 40), 3, ("roll+mu", "slip+mu"); H = load_hits(); FO = {i: te for i, te in folds(H).items() if i != "all"}; m = np.array([h["match"] for h in H])
def learn(part, of):
    D, D3 = build(H, (0.5,))[0], build(H, (0.2, 0.5, 1.0))[0]; t0 = time.time(); todo = [(i, r) for i in FO for r in range(DRAWS)][part::of]
    for i, r in todo:
        pool = np.setdiff1d(np.arange(len(H)), FO[i]); order = np.random.default_rng([20261225, int(i), r]).permutation(pool)
        for n in SIZES:
            f0 = OUT / f"fold{i}_draw{r}_n{n}.json"
            if f0.exists(): continue
            tr = np.sort(order[:n]); S10.BATCH = n; res = {}
            for f in FILTERS:
                best = None
                for j in range(3):
                    v, on, q = S10.learn(D, tr, tr, f, j, 200, 0.08, 1); th = K.to_params(v, on)
                    if best is None or q["train_error"] < best[0]: best = q["train_error"], th
                res[f] = dict(train_mm=1000 * best[0], numbers={k: float(x) for k, x in best[1].items()}, error_mm=(1000 * K.launch_rms(best[1], D3, GEO, f.startswith("slip"), ids=FO[i], threads=1)).tolist())
            f0.write_text(json.dumps(dict(fold=i, draw=r, n=n, train=tr.tolist(), test=FO[i].tolist(), **res))); print(f"fold {i} draw {r} n {n}: " + ", ".join(f"{f} {np.nanmean(np.array(res[f]['error_mm'])[:, 1]):.1f}" for f in FILTERS) + f"  ({time.time() - t0:.0f} s)", flush=True)
def table():
    E = {(n, f): np.full((DRAWS, len(H), 3), np.nan) for n in SIZES for f in FILTERS}
    for p in glob.glob(str(OUT / "fold*.json")):
        q = json.loads(Path(p).read_text())
        for f in FILTERS: E[q["n"], f][q["draw"], q["test"]] = np.array(q[f]["error_mm"], float)
    D3 = build(H, (0.2, 0.5, 1.0))[0]; full = {}
    for f in FILTERS:
        e = np.full((len(H), 3), np.nan)
        for i, te in FO.items(): th = min((json.loads(Path(x).read_text()) for x in glob.glob(str(R / f"outputs/real_ball/learned_v2/{f}_fold{i}_s?.json"))), key=lambda r: r["train_error"])["numbers"]; e[te] = 1000 * K.launch_rms(th, D3, GEO, f.startswith("slip"), ids=te, threads=1)
        full[f] = e[None]
    sim = {f: 1000 * K.launch_rms(min((json.loads(Path(x).read_text()) for x in glob.glob(str(R / f"outputs/step3/B_all_real/{f}_s?.json"))), key=lambda r: r["train_error"])["numbers"], D3, GEO, f.startswith("slip"), threads=1)[None] for f in FILTERS}
    print("Error 0.5 s ahead (mm) on hits of matches that were not used for learning; mean over 3 draws (each draw alone)\nhits for learning     rolling filter              slip filter                 slip - rolling [95 %]        better hits   learned friction and restitution of the slip filter")
    for n, e in [("0 (simulator B)", sim)] + [(n, {f: E[n, f] for f in FILTERS}) for n in SIZES] + [("about 79", full)]:
        a, b = (np.nanmean(e[f][..., 1], 0) for f in FILTERS); d = b - a; o = np.isfinite(d); lo, hi = interval(d[o], m[o]); each = lambda f: "/".join(f"{x:.0f}" for x in np.nanmean(e[f][..., 1], 1)) if len(e[f]) > 1 else ""
        print(f"{str(n):18s} {np.nanmean(a):8.1f}  {('(' + each('roll+mu') + ')') if each('roll+mu') else '':16s} {np.nanmean(b):8.1f}  {('(' + each('slip+mu') + ')') if each('slip+mu') else '':16s} {d[o].mean():+8.1f} [{lo:+.1f}, {hi:+.1f}]   {(d[o] < 0).sum()} of {o.sum()}" + (f"   ({int(np.isfinite(e['slip+mu'][..., 1]).sum())} errors)" if o.any() else ""))
learn(int(A[1]), int(A[2])) if A[0] == "learn" else table()
