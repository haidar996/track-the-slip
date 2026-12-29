"""ADDED AFTER THE RESULT OF compare.py WAS KNOWN (2026-12-29), therefore exploratory: what does a robot get if it uses the filter for all forecasts that a path fit cannot make, and the path fit for the others?
The rules asked only for "path fit where possible, else the rolling filter".  Nothing is learned here; same forecasts, frozen constants, same statistics.  Also: how large the lead of the path fit is in windows of the time since the hit, with intervals,
and the few hits for which the second program found another solution of the fit.
Run from ball_estimation/:  python3 -W ignore -B experiments/review_7_2026-12-29/combine.py"""
import os; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import sys, json; sys.dont_write_bytecode = True; sys.argv = sys.argv[:1]
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, learn_place as LP, path_fit as Q
from scipy.stats import wilcoxon
K, RD, T, R = LP.K, Q.RD, Q.T, LP.R; C = json.loads((HERE / "constants.json").read_text()); Z = np.load(R / "outputs/review_7/compare_test.npz", allow_pickle=True); OUT = {}
for y in ("2026", "2025"):
    H, TH = Q.event(y, "test"); m = np.array([h["match"] for h in H]); n = len(H); D, when = RD.build(H, (0.5,)); F = Q.Fits(H, D, when); good = Q.second_wall(H, F); use = F.use.copy(); use[F.f] = good; ok = D["ok"].reshape(-1).astype(bool); mask = lambda o: D | dict(ok=np.ascontiguousarray(o, np.uint8).reshape(D["ok"].shape), count=np.bincount(F.hit, o, n).astype(int)[:, None])
    P = {"slip": TH["slip"], "rolling": TH["rolling"], "slip+place": C["filters"][f"{y}|slip+place"]["numbers"]}; Q.run(F, "prior", np.array(C["path_fit"][y]["prior"]["th"]), n); fit = Q.rms(F, good, n); assert np.nanmax(np.abs(fit - Z[f"{y}|after|path fit"])) < 1e-9
    nb, nr = mask(use)["count"][:, 0], mask(ok & ~use)["count"][:, 0]; E = {k: Z[f"{y}|all|{k}"][:, 1] for k in P}; OUT[y] = {"served": [int(use.sum()), int(ok.sum())]}
    for k in P: r = LP.errors(k, P[k], mask(ok & ~use)); c = np.sqrt((np.where(nb, fit, 0) ** 2 * nb + np.where(nr, r, 0) ** 2 * nr) / np.maximum(nb + nr, 1)); c[nb + nr == 0] = np.nan; E[f"{k}, then fit"] = c
    assert np.nanmax(np.abs(E["rolling, then fit"] - Z[f"{y}|both"])) < 1e-9
    def pair(name, a, b):
        g = T.compare(a, b, m); d = (a - b)[np.isfinite(a - b)]; p = float(wilcoxon(d).pvalue); OUT[y][name] = dict(a=float(np.nanmean(a[np.isfinite(b)])), b=float(np.nanmean(b[np.isfinite(a)])), difference=float(g["difference"]), low=float(g["low"]), high=float(g["high"]), hits_better=int(g["hits_better"]), hits=int(g["hits"]), matches_better=int(g["matches_better"]), matches=int(g["matches"]), p_two_sided=p)
        print(f"   {name:52s} {g['a']:5.1f} against {g['b']:5.1f}: {g['difference']:+5.1f} [{g['low']:+.1f}, {g['high']:+.1f}], better in {g['hits_better']} of {g['hits']} hits, {g['matches_better']} of {g['matches']} matches, p = {p:.1e} (two-sided)")
    print(f"===== {y}: the path fit serves {use.sum()} of {ok.sum()} forecasts ({100 * use.sum() / ok.sum():.0f} %)\nALL FORECASTS, 0.5 s ahead"); pair("slip, then fit - slip", E["slip, then fit"], E["slip"]); pair("slip, then fit - rolling, then fit", E["slip, then fit"], E["rolling, then fit"]); pair("slip, then fit - slip+place", E["slip, then fit"], E["slip+place"]); pair("slip+place, then fit - slip+place", E["slip+place, then fit"], E["slip+place"]); pair("slip, then fit - rolling", E["slip, then fit"], E["rolling"])
    print("AFTER THE HIT, by the time since the hit: path fit - slip")
    for lo, hi in ((0, .15), (.15, .30), (.30, .60)):
        w = np.zeros(len(use), bool); w[F.f] = good & (F.now >= lo) & (F.now < hi); q = w[F.f]; j = F.hit[F.f]; k = np.bincount(j[q], minlength=n); a = np.sqrt(np.bincount(j[q], F.single[q] ** 2, n) / np.where(k, k, np.nan)); pair(f"window {lo:.2f}-{hi:.2f}: path fit - slip", a, LP.errors("slip", P["slip"], mask(w)))
(R / "outputs/review_7/combine.json").write_text(json.dumps(OUT, indent=1))
