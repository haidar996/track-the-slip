"""Review 7: does our filter lose accuracy because it has no uncertainty for the PLACE of the wall?  At a bounce the filter adds uncertainty to speed (sig_b) and spin (sig_w) but not to the position.  On real balls the wall is often 20 mm or more
away from the assumed place, and a hopping ball appears shifted.  The guess (written before the first run, 2026-12-29): a wrong place then becomes a wrong speed; learning protects the filter with a large assumed camera noise (36 mm in 2026,
real noise 1 mm), and this makes it slow after a bounce.  Test: one more learned constant sig_p (m), added to the position variance at every bounce (copy of the core in this folder; sig_p = 0 is exactly the published filter).
The rolling filter gets the same constant.  If the guess is right: smaller error after the hit, and a smaller assumed camera noise.
PILOT: only the LEARNING hits (2026: 90, 2025: 40).  in = all learning hits, warm start at the published constants;  cv = every match forecast with constants learned without it (same start for both versions, so that the comparison is fair).
CROSS CHECK (cv, written before its first run): every match is forecast with constants learned WITHOUT it.  All versions start at the published constants of the OTHER event, so nothing of the left-out match can come in through the start; 100 steps.
Versions: slip and rolling filter, each without and with sig_p, and the path fit "fixed" of path_fit.py (its constants start at generic values).  Compared 0.5 s ahead (a) over all forecasts (filters), (b) over the forecasts made after the hit with at
least 5 pictures of the new motion and without a second wall (ball more than 10 cm from the side wall until the target), because the path fit cannot do more.  Rule for the recommendation: a full comparison on the test hits is worth it if, over both
events together, sig_p lowers the error of the slip filter in (a) and its interval over matches lies below zero, or if the path fit is better than the published slip filter in (b).
Run from ball_estimation/:  OMP_NUM_THREADS=1 nice -n 19 python3 -W ignore -B experiments/review_7_2026-12-29/wall_place.py in 2026|2025 [steps]  |  cv 2026|2025 FOLDS (0,1,...)  |  table"""
import sys, json, time, os; sys.dont_write_bytecode = True; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
from pathlib import Path
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]; sys.path.insert(0, str(HERE)); import slipkf as K; assert "review_7" in K.__file__
sys.path[:0] = [str(HERE), str(R / "experiments/real_ball"), str(R / "experiments")]
import numpy as np, path_fit as Q
assert Q.K is K and Q.RD.K is K; K._core.slipkf_mode(0); K._core.slipkf_place(int(os.environ.get("PLACE", 1))); LO = np.array([np.log(v[2]) if v[0] else v[2] for v in K.SPEC.values()]); HI = np.array([np.log(v[3]) if v[0] else v[3] for v in K.SPEC.values()])


def learn(D, ids, th, slip, place, steps, lr=0.03, start=0.02):
    """Adam with exact gradient from the constants th; the best step counts.  place: also learn sig_p."""
    on = np.array([(n in K.active(slip, True, False)) or (place and n == "sig_p") for n in K.NAMES]); v = K.to_vec({n: 0.0 for n in K.NAMES} | dict(th) | {"sig_p": start if place else 0.0}); m, s, best = np.zeros(len(v)), np.zeros(len(v)), (np.inf, v)
    for i in range(steps):
        e, g = K.loss_grad(v, on, D, Q.RD.GEO, slip, ids=np.asarray(ids, np.int32)); best = min(best, (e, v.copy()), key=lambda x: x[0]); m, s = .9 * m + .1 * g, .999 * s + .001 * g * g; v = np.where(on, np.clip(v - lr * min(1, 3 * (1 - i / steps)) * (m / (1 - .9 ** (i + 1))) / (np.sqrt(s / (1 - .999 ** (i + 1))) + 1e-12), LO, HI), v)
    return K.to_params(best[1], on)


rms = lambda th, D, slip, ids=None: 1000 * K.launch_rms(th, D, Q.RD.GEO, slip, ids=ids, threads=1)[:, 0]
if __name__ == "__main__" and ARG[0] == "table":
    Z = {y: [np.load(p, allow_pickle=True) for p in sorted((R / "outputs/review_7").glob(f"cv_{y}_*.npz"))] for y in ("2026", "2025")}; what = "table"; cat = lambda y, k: np.concatenate([z[k] for z in Z[y]])
    for y in ("2026", "2025", "both"):
        g = (lambda k: cat(y, k)) if y != "both" else (lambda k: np.concatenate([cat(q, k) for q in Z])); m = g("match"); print(f"\n{y}: {len(m)} hits, {len(set(m))} matches; every match with constants learned without it; mean (median) error 0.5 s ahead, mm")
        for part, txt in (("a", "all forecasts"), ("b", "after the hit, at least 5 pictures, no second wall")):
            ks = [k for k in Z["2026"][0].files if k.startswith(part + "|")]; print(f"  {txt} ({np.isfinite(g(ks[0])).sum()} hits): " + ", ".join(f"{k[2:]} {np.nanmean(g(k)):.1f} ({np.nanmedian(g(k)):.1f})" for k in ks))
            for u, v in ([("slip + place", "slip"), ("rolling + place", "rolling"), ("slip", "rolling"), ("slip + place", "rolling + place")] + ([("path fit", "slip"), ("path fit", "slip + place")] if part == "b" else [])): c = Q.T.compare(g(f"{part}|{u}"), g(f"{part}|{v}"), m); print(f"     {u:16s} minus {v:16s} {c['difference']:+6.1f} [{c['low']:+.1f}, {c['high']:+.1f}], better in {c['hits_better']} of {c['hits']} hits, {c['matches_better']} of {c['matches']} matches")
if __name__ == "__main__" and ARG[0] in ("in", "cv"):
    what, year = ARG[:2]; steps = int(ARG[2]) if len(ARG) > 2 and what == "in" else 60; t0 = time.time(); H, TH = Q.event(year, "learn"); mt = np.array([h["match"] for h in H]); D, when = Q.RD.build(H, (0.5,)); F = Q.Fits(H, D, when); late = D | dict(ok=np.ascontiguousarray(F.use, np.uint8).reshape(D["ok"].shape), count=np.bincount(F.hit, F.use, len(H)).astype(int)[:, None]); ids = np.arange(len(H))
    if what == "in":
        print(f"LEARNING HITS {year}, constants learned on all {len(H)} hits; mean (median) error 0.5 s ahead, all forecasts | forecasts after the hit"); show = lambda n, th, slip: print(f"  {n:34s} {np.nanmean(rms(th, D, slip)):6.1f} ({np.nanmedian(rms(th, D, slip)):5.1f}) | {np.nanmean(rms(th, late, slip)):6.1f} ({np.nanmedian(rms(th, late, slip)):5.1f})   camera noise {1000 * th['sigma']:.1f} mm, place {1000 * th.get('sig_p', 0):.1f} mm, speed after a bounce {th['sig_b']:.2f}   {time.time() - t0:.0f} s", flush=True)
        for n, slip in (("slip", True), ("rolling", False)):
            show(f"{n}, published", TH[n], slip)
            for p in (False, True): th = learn(D, ids, TH[n], slip, p, steps); show(f"{n}, {steps} more steps" + (", with sig_p" if p else ""), th, slip); (R / "outputs/review_7").mkdir(exist_ok=True); (R / f"outputs/review_7/place_{year}_{n}_{int(p)}.json").write_text(json.dumps(th))


VERS = {"slip": (True, False), "slip + place": (True, True), "rolling": (False, False), "rolling + place": (False, True)}
OUT = R / "outputs/review_7"


def second_wall(H, F):
    """Forecasts for which the ball stays more than 10 cm away from the side walls from the hit until the target."""
    g = np.zeros(len(F.f), bool)
    for k, j in enumerate(F.f): h = H[F.hit[j]]; q = (h["td"] > 0) & (h["td"] <= F.at[j] + 0.5 + 1e-9); g[k] = np.abs(h["xd"][q, 1]).max() < Q.RD.L - 0.1
    return g


if __name__ == "__main__" and what == "cv":
    OTHER = Q.event({"2026": "2025", "2025": "2026"}[year], "learn")[1]; H, TH = Q.event(year, "learn"); names_ = sorted(set(mt)); good = second_wall(H, F); mk = F.use.copy(); mk[F.f] = good; b = D | dict(ok=np.ascontiguousarray(mk, np.uint8).reshape(D["ok"].shape), count=np.bincount(F.hit, mk, len(H)).astype(int)[:, None]); OUT.mkdir(exist_ok=True)
    for i in map(int, ARG[2].split(",")):
        te = np.flatnonzero(mt == names_[i]); tr = np.flatnonzero(mt != names_[i]); out = dict(te=te)
        for n, (slip, place) in VERS.items(): th = learn(D, tr, OTHER["slip" if slip else "rolling"], slip, place, 100, lr=0.06); out |= {f"a|{n}": rms(th, D, slip, te.astype(np.int32)), f"b|{n}": rms(th, b, slip, te.astype(np.int32)), f"th|{n}": np.array([th["sigma"], th["sig_p"]])}
        for n in ("slip", "rolling", "constant"): Q.K._core.slipkf_mode(1 if n == "constant" else 0); out[f"b|{n}, published (inside)"] = rms(TH[n], b, n != "rolling", te.astype(np.int32)); K._core.slipkf_mode(0)
        G = F.w.copy(); keep = np.isin(F.hit[F.f], tr) & good; full = F.w.copy()
        def e(th, sel): r = Q.run(F, "fixed", th, len(H)); d = F.single ** 2 * sel; k = np.bincount(F.hit[F.f], sel, len(H)); return np.sqrt(np.bincount(F.hit[F.f], d, len(H)) / np.where(k, k, np.nan))
        S = Q.START["fixed"]; z = Q.minimize(lambda v: np.nanmean(e(v, keep)), S, method="Nelder-Mead", options=dict(maxfev=80, xatol=.02, fatol=.05, initial_simplex=np.vstack([S, S + .4 * np.eye(4)]))); out["b|path fit"] = e(z.x, good)[te]; out["th|path fit"] = z.x
        np.savez(OUT / f"cv_{year}_{i}.npz", match=mt[te], **out); print(f"{year} fold {i} ({len(te)} hits): " + ", ".join(f"{n} {np.nanmean(out['a|' + n]):.1f}" for n in VERS) + f"; after the hit: " + ", ".join(f"{n} {np.nanmean(out['b|' + n]):.1f}" for n in (*VERS, "path fit")) + f"   {time.time() - t0:.0f} s", flush=True)
