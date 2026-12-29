"""Comparison with the closest idea (path fit) and with an uncertain place of the wall.  Rules: docs/path_fit_and_wall_place_design.md.  'learn' = learning hits (to test the program), 'test' = the 523 known test hits, ONCE.
Run from ball_estimation/:  python3 -W ignore -B experiments/review_7_2026-12-29/compare.py learn|test"""
import os; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import sys, json, time; sys.dont_write_bytecode = True; PART = sys.argv[1]; sys.argv = sys.argv[:1]; assert PART in ("learn", "test")
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, learn_place as LP, path_fit as Q
from scipy.stats import wilcoxon
K, RD, T, R = LP.K, Q.RD, Q.T, LP.R; OUT = R / f"outputs/review_7/compare_{PART}.json"; assert PART == "learn" or not OUT.exists(), "the test hits were already compared"; read = lambda p: json.loads(Path(p).read_text())
NAMES = dict(slip="slip", rolling="rolling", constant="constant+place") | {v: v for v in LP.VERS if v.endswith("place")}          # method -> version of the program (constant without place: sig_p = 0)
FROZEN = read(HERE / "constants.json")          # learned on the learning hits only, frozen before the test hits are used
WINDOWS = ((0.0, 0.15), (0.15, 0.30), (0.30, 0.60)); RES, SAVE = {}, {}


def published(y, H):
    """Published errors 0.5 s ahead of slip and rolling filter on the test hits."""
    if y == "2026": z = np.load(T.NEW / "result.npz", allow_pickle=True); return z["E|slip+mu"][:, 1], z["E|roll+mu"][:, 1]
    z = np.load(R / "outputs/real_ball_2025/result.npz", allow_pickle=True); u = z["kind"] == 0; return z["E|ours"][u][:, 1], z["E|rolling"][u][:, 1]


for y in ("2026", "2025"):
    t0 = time.time(); H, TH = Q.event(y, PART); m = np.array([h["match"] for h in H]); n = len(H); D, when = RD.build(H, (0.5,)); D3 = RD.build(H, (0.2, 0.5, 1.0))[0]; P = {k: TH[k] for k in ("slip", "rolling", "constant")} | {v: FROZEN["filters"][f"{y}|{v}"]["numbers"] for v in NAMES if v.endswith("place")}
    A = {k: LP.errors(NAMES[k], P[k], D3, 3) for k in P}
    if PART == "test":
        for k, e in zip(("slip", "rolling"), published(y, H)): d = np.nanmax(np.abs(A[k][:, 1] - e)); assert d < 1e-6, (y, k, d)
    F = Q.Fits(H, D, when); good = Q.second_wall(H, F); use = F.use.copy(); use[F.f] = good; ok = D["ok"].reshape(-1).astype(bool); mask = lambda o: D | dict(ok=np.ascontiguousarray(o, np.uint8).reshape(D["ok"].shape), count=np.bincount(F.hit, o, n).astype(int)[:, None])
    c = FROZEN["path_fit"][y]; kind = min(c, key=lambda k: c[k]["learning_error"]); fits = {}
    for k in c: Q.run(F, k, np.array(c[k]["th"]), n); fits[k] = (Q.rms(F, good, n), F.single.copy())
    B = {k: LP.errors(NAMES[k], P[k], mask(use)) for k in P} | {"path fit": fits[kind][0]}; rest = LP.errors("rolling", P["rolling"], mask(ok & ~use)); nb, nr = mask(use)["count"][:, 0], mask(ok & ~use)["count"][:, 0]; both = np.sqrt((np.where(nb, B["path fit"], 0) ** 2 * nb + np.where(nr, rest, 0) ** 2 * nr) / np.maximum(nb + nr, 1)); both[nb + nr == 0] = np.nan
    print(f"\n===== {'TEST' if PART == 'test' else 'LEARNING'} HITS {y}: {n} hits, {len(set(m))} matches" + ("; published errors reproduced" if PART == "test" else "") + f"; path fit: version '{kind}' (smallest learning error)")
    print("ALL FORECASTS, mean error 0.2 / 0.5 / 1.0 s ahead (median 0.5 s)"); [print(f"   {k:15s} " + " / ".join(f"{x:5.1f}" for x in np.nanmean(A[k], 0)) + f"   ({np.nanmedian(A[k][:, 1]):.1f})") for k in A]; print(f"   path fit where possible, else rolling filter: {np.nanmean(both):.1f} ({np.nanmedian(both):.1f}) at 0.5 s")
    print(f"AFTER THE HIT, at least {Q.NMIN} pictures, no second wall: {int(use.sum())} of {int(ok.sum())} forecasts, {np.isfinite(B['slip']).sum()} hits; mean (median) 0.5 s ahead"); [print(f"   {k:15s} {np.nanmean(v):5.1f} ({np.nanmedian(v):.1f})") for k, v in B.items()]; print("   other versions of the path fit: " + ", ".join(f"{k} {np.nanmean(v[0]):.1f} ({np.nanmedian(v[0]):.1f})" for k, v in fits.items() if k != kind))
    r = RES[y] = dict(hits=n, matches=len(set(m)), kind=kind, forecasts=int(ok.sum()), after=int(use.sum()), hits_after=int(np.isfinite(B["slip"]).sum()), all={k: np.nanmean(v, 0).tolist() for k, v in A.items()}, both=float(np.nanmean(both)), b={k: float(np.nanmean(v)) for k, v in B.items()}, b_median={k: float(np.nanmedian(v)) for k, v in B.items()}, versions={k: float(np.nanmean(v[0])) for k, v in fits.items()}, pairs={}, windows={}, parts={})
    def pair(name, a, b, two=False):
        g = T.compare(a, b, m); d = (a - b)[np.isfinite(a - b)]; g.pop("by_match"); g["p"] = float(wilcoxon(d).pvalue if two else g["p"]); g["two_sided"] = two; r["pairs"][name] = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) if not isinstance(v, (str, bool)) else v for k, v in g.items()}
        print(f"   {name:52s} {g['a']:5.1f} against {g['b']:5.1f}: {g['difference']:+5.1f} [{g['low']:+.1f}, {g['high']:+.1f}], better in {g['hits_better']} of {g['hits']} hits, {g['matches_better']} of {g['matches']} matches, p = {g['p']:.1e}{' (two-sided)' if two else ''}")
    print("COMPARISONS after the hit (same forecasts)"); [pair(f"after: {a} - {b}", B[a], B[b], a == "path fit") for a, b in (("path fit", "slip"), ("path fit", "slip+place"), ("path fit", "constant"), ("path fit", "rolling"), ("slip+place", "slip"), ("slip", "rolling"))]
    print("COMPARISONS over all forecasts"); [pair(f"all: {a} - {b}", A[a][:, 1], A[b][:, 1]) for a, b in (("slip+place", "slip"), ("rolling+place", "rolling"), ("constant+place", "constant"), ("slip", "rolling"), ("slip+place", "rolling+place"), ("slip+place", "constant+place"))]; pair("all: slip - path fit where possible, else rolling", A["slip"][:, 1], both, True); pair("all: slip+place - path fit where possible, else rolling", A["slip+place"][:, 1], both, True)
    print("BY TIME SINCE THE HIT (same forecasts as above), mean (median)")
    for lo, hi in WINDOWS:
        w = np.zeros(len(use), bool); w[F.f] = good & (F.now >= lo) & (F.now < hi); q = w[F.f]; j = F.hit[F.f]; k = np.bincount(j[q], minlength=n); e = {x: LP.errors(NAMES[x], P[x], mask(w)) for x in ("rolling", "constant", "slip", "slip+place")} | {"path fit": np.sqrt(np.bincount(j[q], fits[kind][1][q] ** 2, n) / np.where(k, k, np.nan))}
        r["windows"][f"{lo}-{hi}"] = {x: [float(np.nanmean(v)), float(np.nanmedian(v))] for x, v in e.items()} | {"hits": int((k > 0).sum())}; print(f"   {lo:.2f} to {hi:.2f} s ({(k > 0).sum()} hits): " + ", ".join(f"{x} {np.nanmean(v):.1f} ({np.nanmedian(v):.1f})" for x, v in e.items()))
    print("BY TIME OF THE HIT, all forecasts, mean")
    for part, (lo, hi) in T.PARTS.items(): w = ok & (F.at >= lo) & (F.at < hi); r["parts"][part] = {x: float(np.nanmean(LP.errors(NAMES[x], P[x], mask(w)))) for x in P}; print(f"   {part:16s} " + ", ".join(f"{x} {v:.1f}" for x, v in r["parts"][part].items()))
    SAVE |= {f"{y}|match": m, f"{y}|both": both} | {f"{y}|all|{k}": v for k, v in A.items()} | {f"{y}|after|{k}": v for k, v in B.items()}; print(f"   ({time.time() - t0:.0f} s)", flush=True)
Q4 = {f"{x}{i}": RES[y]["pairs"][n] for x, n in (("A", "after: path fit - slip"), ("B", "all: slip+place - slip")) for i, y in ((1, "2026"), (2, "2025"))}; order = sorted(Q4, key=lambda k: Q4[k]["p"]); top = 0.0; print("\nFOUR MAIN QUESTIONS (Holm over 4)")
for i, k in enumerate(order): top = max(top, (4 - i) * Q4[k]["p"]); Q4[k]["p_holm"] = min(top, 1.0)
for k, g in Q4.items(): s = g["p_holm"] < .05 and (g["high"] < 0 or (k[0] == "A" and g["low"] > 0)); g["shown"] = bool(s); print(f"   {k}: {g['difference']:+.1f} mm [{g['low']:+.1f}, {g['high']:+.1f}], corrected p = {g['p_holm']:.1e}: " + ("SHOWN" if s else "not shown"))
np.savez_compressed(OUT.with_suffix(".npz"), **SAVE); OUT.write_text(json.dumps(dict(part=PART, made=time.strftime("%F %T %z"), events=RES, main=Q4), indent=1))
