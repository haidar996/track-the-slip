"""How much must the ball slide after a bounce?  Rules: docs/slip_sweep_design.md.  Analysis after the tests on the known real hits.
Run from ball_estimation/:  python3 -W ignore -B experiments/slip_sweep_2026-12-29/sweep.py learn WORKERS   |   ... check   |   ... test
check: only the published filter with a learned constant, which must give its published errors.  test: all values at once, when all 72 learning runs are there."""
import os; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import sys, json, time; sys.dont_write_bytecode = True; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
from pathlib import Path
from multiprocessing import Pool
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "experiments/review_7_2026-12-29"))
import numpy as np, learn_place as LP
K, Q, S10 = LP.K, LP.Q, LP.S10; RD, T = Q.RD, Q.T; OUT = R / "outputs/slip_sweep"; X = [0.25 * i for i in range(11)] + [3.0]; N = K.NAMES.index("rho_n"); HERE_LO, HERE_HI = S10.LO.copy(), S10.HI.copy(); read = lambda p: json.loads(Path(p).read_text())


def no_step(loss_grad):
    """The fixed slip takes no part in the learning: its gradient is zero, so it cannot shorten the steps of the other constants (the program limits the length of the whole gradient)."""
    def f(*a, **k): l, g = loss_grad(*a, **k); g[N] = 0.0; return l, g
    return f


K.loss_grad = no_step(K.loss_grad)


def constant():
    """Filter with a constant slip after a bounce, as published (place of the wall exact)."""
    f = LP.setup("constant"); K.SPEC["sig_p"] = (*K.SPEC["sig_p"][:4], "off"); return f


def job(a):
    year, x, j = a; out = OUT / f"{year}_{x:.2f}_s{j}.json"
    if out.exists(): return f"{year} slip {x:.2f} start {j}: there"
    H, _ = Q.event(year, "learn"); D = RD.build(H, (0.5,))[0]; f = constant(); S10.LO[:], S10.HI[:] = HERE_LO, HERE_HI; S10.LO[N] = S10.HI[N] = x; S10.BATCH = len(H); t = time.time(); ids = np.arange(len(H)); vec, on, r = S10.learn(D, ids, ids, f, j, 200, 0.08, 1); th = K.to_params(vec, on); assert th["rho_n"] == x
    tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(dict(year=year, slip=x, start=j, train_error=r["train_error"], at_bound=r["at_bound"], numbers={k: float(th[k]) for k, o in zip(K.NAMES, on) if o}, skipped=r["skipped_steps"], seconds=time.time() - t), indent=1)); tmp.rename(out); return f"{year} slip {x:.2f} start {j}: learning error {1000 * r['train_error']:.1f} mm, {time.time() - t:.0f} s"


if __name__ == "__main__" and ARG[0] == "learn":
    J = [(y, x, j) for j in range(3) for y in ("2026", "2025") for x in X]; t0 = time.time()
    with Pool(int(ARG[1])) as p:
        for n, m in enumerate(p.imap_unordered(job, J), 1): print(f"{n}/{len(J)} {m}   {(time.time() - t0) / 60:.1f} min", flush=True)


USED = [1, 3, 4, 5]          # 0.5 s ahead.  0.2 s ahead, two forecasts of one hit of 2026 differ by 5 and 7 mm from the older program: the ball is seen behind the assumed wall, the estimate rattles there without speed, and rounding decides about the step of the next bounce


def windows(y):
    """Known test hits of one event, scored as in the published analyses: columns 0.2 / 0.5 / 1.0 s ahead, then 0.5 s ahead before / over / after the hit.  First the published filter as a check."""
    H, TH = Q.event(y, "test"); m = np.array([h["match"] for h in H]); C = np.load(R / "outputs/review_constant_slip/result.npz", allow_pickle=True); assert list(m) == list(C[f"{y}|match"])
    W = [RD.build(H, (0.2, 0.5, 1.0))[0]] + [RD.build(H, (0.5,), w)[0] for w in T.PARTS.values()]; constant(); err = lambda th: np.concatenate([1000 * K.launch_rms(th, d, RD.GEO, True, threads=1) for d in W], 1)
    known = err(TH["constant"]); far = np.nanmax(np.abs(known - C[f"{y}|constant"])[:, USED]); assert far < 1e-6, far; print(f"{y}: {len(H)} test hits, {len(set(m))} matches; published filter, learned slip {TH['constant']['rho_n']:.2f}: {np.nanmean(known[:, 1]):.1f} mm (largest difference to the stored errors {far:.0e} mm)"); return m, known, err, TH["constant"]["rho_n"]


def lowest(E, m, n=10000):
    """Value with the smallest mean error, and the middle 95 % of this place when whole matches are drawn again."""
    u = sorted(set(m)); ok = np.isfinite(E); S = np.array([[e[(m == k) & o].sum() for k in u] for e, o in zip(E, ok)]); N = np.array([[((m == k) & o).sum() for k in u] for o in ok]); i = np.random.default_rng(0).integers(0, len(u), (n, len(u)))
    q = np.array(X)[(S[:, i].sum(2) / N[:, i].sum(2)).argmin(0)]; return int((S.sum(1) / N.sum(1)).argmin()), [float(v) for v in np.percentile(q, (2.5, 97.5))]


def test():
    J = [(y, x, j) for y in ("2026", "2025") for x in X for j in range(3)]; miss = [a for a in J if not (OUT / f"{a[0]}_{a[1]:.2f}_s{a[2]}.json").exists()]; assert not miss, f"learning runs missing: {len(miss)}"
    pictures = read(R / "outputs/all_methods/slip_amount.json"); keep = ("difference", "low", "high"); OUTJ, Z = {}, {}
    for y in ("2026", "2025"):
        m, known, err, learned = windows(y); L = [min((read(OUT / f"{y}_{x:.2f}_s{j}.json") for j in range(3)), key=lambda r: r["train_error"]) for x in X]; assert all(r["numbers"]["rho_n"] == x for r, x in zip(L, X)); E = np.array([err(r["numbers"]) for r in L]); o = OUTJ[y] = dict(learned_slip=learned, pictures=pictures[y]["balls"], slip=X, learning_error=[1000 * r["train_error"] for r in L])
        for name, c in (("all", 1), ("after", 5)):
            e = E[:, :, c]; b, place = lowest(e, m); d = [T.compare(v, known[:, c], m) for v in e]; g = {str(x): {k: float(T.compare(e[b], e[X.index(x)], m)[k]) for k in keep} for x in (0.0, 1.0, 3.0)}
            o[name] = dict(mean=[float(np.nanmean(v)) for v in e], learned=float(np.nanmean(known[:, c])), against_learned=[{k: float(q[k]) for k in keep} for q in d], lowest=X[b], lowest_interval=place, lowest_against=g, not_clearly_worse=[x for x, q in zip(X, d) if q["low"] <= 0])
            print(f"   {'all scored forecasts' if name == 'all' else 'forecasts after the hit'}: lowest at {X[b]:.2f} {place}; not clearly worse than the learned constant: {o[name]['not_clearly_worse']}"); [print(f"      lowest minus slip {x}: {q['difference']:+.1f} [{q['low']:+.1f}, {q['high']:+.1f}]") for x, q in g.items()]
            print("      slip     learning error   test error   minus the learned constant"); [print(f"      {x:4.2f}     {l:6.1f}         {v:6.1f}      {q['difference']:+6.1f} [{q['low']:+.1f}, {q['high']:+.1f}]") for x, l, v, q in zip(X, o["learning_error"], o[name]["mean"], d)]
        lo, mid, hi = o["pictures"]; a, b = o["all"]["lowest_interval"]; o["valley"] = all(q["high"] < 0 for q in o["all"]["lowest_against"].values()); o["fits_pictures"] = bool(a <= hi and b >= lo); print(f"   slip in the images {mid:.2f} [{lo:.2f}, {hi:.2f}]   rule 1 (valley): {o['valley']}   rule 2 (valley fits the images): {o['fits_pictures']}"); Z |= {f"{y}|errors": E, f"{y}|match": m, f"{y}|learned": known}
    np.savez_compressed(OUT / "result.npz", slip=np.array(X), **Z); (OUT / "result.json").write_text(json.dumps(OUTJ, indent=1))


if __name__ == "__main__" and ARG[0] == "check": [windows(y) for y in ("2026", "2025")]; print("windows:", T.PARTS)
if __name__ == "__main__" and ARG[0] == "test": test()
