"""What does the friction law still give on real balls, if a learned constant slip is as accurate when enough hits of the event are there?  Two candidates, both described only (no tests), everything is reported:
  few       learning on 10 real hits: same draws, folds and program as experiments/limits_2026-12-25/learning_curve.py (90 learning hits of 2026, one match left out, 3 draws, 3 starts); stored result of our filter 68.7 mm, rolling filter 78.3 mm
  transfer  constants learned on one event, used on the test hits of the other one (analysis after the tests)
Usage (from ball_estimation/): few.py learn PART PARTS [N] | table"""
import sys, json, glob, time; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[3]; S = Path(__file__).resolve().parent; A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, str(S))
import slipkf as K; assert "constant_slip" in K.__file__
import numpy as np
for n, g in (("c_t", "all"), ("mu_w", "off"), ("rho_n", "all"), ("rho_t", "all")): K.SPEC[n] = (*K.SPEC[n][:4], g)
sys.path[:0] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import step_10b_learn as L, real_data as RD, real_test as T
from real_learn import folds, interval
assert L.K is K and RD.K is K; OUT = R / "outputs/review_constant_slip"; CUR = R / "outputs/limits/curve"; HS = (0.2, 0.5, 1.0); L.GEO = RD.GEO
if A[0] == "learn":
    K._core.slipkf_mode(1); H = RD.load_hits(); FO = {i: te for i, te in folds(H).items() if i != "all"}; D, D3 = RD.build(H, (0.5,))[0], RD.build(H, HS)[0]; n = int(A[3]) if len(A) > 3 else 10; t0 = time.time(); (OUT / "few").mkdir(exist_ok=True)
    for i, r in [(i, r) for i in FO for r in range(3)][int(A[1])::int(A[2])]:
        p = OUT / f"few/fold{i}_draw{r}_n{n}.json"
        if p.exists(): continue
        tr = np.sort(np.random.default_rng([20261225, int(i), r]).permutation(np.setdiff1d(np.arange(len(H)), FO[i]))[:n]); assert tr.tolist() == json.loads((CUR / p.name).read_text())["train"]; L.BATCH = n; best = None
        for j in range(3):
            v, on, q = L.learn(D, tr, tr, "slip+mu", j, 200, 0.08, 1); th = K.to_params(v, on)
            if best is None or q["train_error"] < best[0]: best = q["train_error"], th
        p.write_text(json.dumps(dict(train_mm=1000 * best[0], test=FO[i].tolist(), numbers={k: float(x) for k, x in best[1].items() if x}, error_mm=(1000 * K.launch_rms(best[1], D3, RD.GEO, True, ids=FO[i], threads=1)).tolist()))); print(f"fold {i} draw {r} n {n}: learning {1000 * best[0]:.1f} mm ({time.time() - t0:.0f} s)", flush=True)
else:
    H = RD.load_hits(); m = np.array([h["match"] for h in H])
    for n in (10, 20):
        F = sorted((OUT / "few").glob(f"*_n{n}.json"))
        if len(F) < 24: continue
        E = {k: np.full((3, len(H), 3), np.nan) for k in ("constant", "slip+mu", "roll+mu")}
        for p in F: r = int(p.name.split("draw")[1][0]); q, o = json.loads(p.read_text()), json.loads((CUR / p.name).read_text()); E["constant"][r, q["test"]] = np.array(q["error_mm"], float); [E[f].__setitem__((r, o["test"]), np.array(o[f]["error_mm"], float)) for f in ("slip+mu", "roll+mu")]
        a = {k: np.nanmean(e[..., 1], 0) for k, e in E.items()}; d = a["slip+mu"] - a["constant"]; o = np.isfinite(d); lo, hi = interval(d[o], m[o]); print(f"{n} hits for learning, 0.5 s ahead (mm; three draws): " + "; ".join(f"{k} {np.nanmean(a[k]):.1f} ({'/'.join('%.0f' % x for x in np.nanmean(E[k][..., 1], 1))})" for k in E) + f";  ours - constant {d[o].mean():+.1f} [{lo:+.1f}, {hi:+.1f}], better in {(d[o] < 0).sum()} of {o.sum()} hits")
    sys.argv = ["run.py", "none"]; Y5 = R / "outputs/real_ball_2025"; J = json.loads((Y5 / "result.json").read_text()); read = lambda p: json.loads(Path(p).read_text())
    class names:
        def __init__(s, keep): s.keep = keep
        def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(s.keep) if (Path(p).parent / f"{k}.npz").exists()]
    con = {y: min((read(OUT / f"constant_{y}_s{j}.json") for j in range(3)), key=lambda r: r["train_mm"])["numbers"] for y in ("2026", "2025")}; q = min((read(Y5 / f"learned/none_s{j}.json") for j in range(3)), key=lambda r: r["train_mm"])["numbers"]; own = {"2026": read(T.LOCKED)["slip+mu"]["numbers"], "2025": {k: v for k, v in q.items() if k in K.SPEC}}
    for y, other in (("2025", "2026"), ("2026", "2025")):
        if y == "2026": RD.OFFSET, RD.glob = 12.0, glob; H = RD.load_hits(T.NEW)
        else: RD.OFFSET, RD.glob = J["offset_mm"], names(J["test_matches"]); H = RD.load_hits(Y5)
        m = np.array([h["match"] for h in H]); D = RD.build(H, HS)[0]; E = {}
        for k, mode, th in (("ours", 0, own[other]), ("constant", 1, con[other])): K._core.slipkf_mode(mode); E[k] = 1000 * K.launch_rms(th, D, RD.GEO, True, threads=1)
        r = T.compare(E["ours"][:, 1], E["constant"][:, 1], m); print(f"test hits of {y} with the constants of {other}: ours {np.nanmean(E['ours'], 0).round(1)}, constant {np.nanmean(E['constant'], 0).round(1)}; ours - constant, 0.5 s: {r['difference']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}], better in {r['matches_better']} of {r['matches']} matches")
