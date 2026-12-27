"""Does the filter need the spin as a STATE, or would a learned constant slip after every bounce do the same?  (Review of the whole work, 2026-12-27.)

Why: our comparison filter "forgets" sets the spin after a bounce to zero (slip = new speed).  That is one special constant.  A reviewer can ask for the best constant.
For a ball that rolls before the bounce and grips the wall our own law gives constants: speed along the wall times 5/7, slip / new speed = 1 + (2/7)/e away from the wall and -2/5 along it.
So a filter without any spin before the bounce, but with these three numbers learned, may be as good as ours.

Filters (everything else as in the paper: same program, launches, batches, 200 steps, three starts, the start with the lowest LEARNING error counts)
  constant : after a bounce the speed along the wall is c_t times the old one, and the slip is rho_n (away from the wall) and rho_t (along the wall) times the new speed.  c_t, rho_n, rho_t are learned
             (instead of the friction number of the wall): 18 numbers, ours has 16.  The spin before the bounce is not used.  Start: c_t = 1, rho = 1 (no spin, the same as "forgets").
  assumed  : at every bounce the ball is taken to roll (whatever the filter believed), then our law.  16 numbers.
Rules, written before the first run:
  1. Simulator C, 147 development launches, camera all_real, learned on B, 0.5 s ahead: ours - constant.  One-sided Wilcoxon p < 0.05 AND 95 % interval below zero = "the state is better than a learned constant".
     Interval above zero = "the constant is better".  Else: "no difference shown".  The launches of the final test are not touched.
  2. The same comparison on the 242 (2026) and 281 (2025) real test hits, learned on the 90 and 40 learning hits: analyses after the tests, intervals over whole matches.
  3. Everything is reported, whatever comes out.  If the constant is as good as ours, the paper must say it, and the words "value of the memory" get this explanation.
Usage (from ball_estimation/): run.py check | learn constant|assumed sim|2026|2025 START | table"""
import sys, json, time; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[3]; S = Path(__file__).resolve().parent; A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, str(S))
import slipkf as K; assert "constant_slip" in K.__file__
import numpy as np
if "constant" in A:
    for n, g in (("c_t", "all"), ("mu_w", "off"), ("rho_n", "all"), ("rho_t", "all")): K.SPEC[n] = (*K.SPEC[n][:4], g)
sys.path[:0] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import step_10b_learn as L, real_data as RD, real_test as T
assert L.K is K and RD.K is K; OUT = R / "outputs/review_constant_slip"; MODE = dict(ours=0, constant=1, assumed=2); HS = (0.2, 0.5, 1.0); GEO_SIM = L.GEO
Y5 = R / "outputs/real_ball_2025"; J = json.loads((Y5 / "result.json").read_text()); read = lambda p: json.loads(Path(p).read_text())


class names:
    def __init__(s, keep): s.keep = keep
    def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(s.keep) if (Path(p).parent / f"{k}.npz").exists()]


def hits(y, part):
    import glob
    if y == "2026": RD.OFFSET, RD.glob = 12.0, glob; return RD.load_hits(T.OLD if part == "learn" else T.NEW)
    RD.OFFSET, RD.glob = J["offset_mm"], names(J["learning_matches" if part == "learn" else "test_matches"]); return RD.load_hits(Y5)


def ours(where):
    if where == "sim": return min((read(R / f"outputs/step3/B_all_real/slip+mu_s{j}.json") for j in range(3)), key=lambda r: r["train_error"])["numbers"]
    if where == "2026": return read(T.LOCKED)["slip+mu"]["numbers"]
    q = min((read(Y5 / f"learned/none_s{j}.json") for j in range(3)), key=lambda r: r["train_mm"])["numbers"]; return {k: v for k, v in q.items() if k in K.SPEC}


def sim(s):
    ids = L.SPLIT["val"] + L.SPLIT["test"]; return K.make_data([L.apply_condition(L.CAM, np.load(R / f"outputs/{L.SETS[s]}/launch_{i:04d}.npz"), L.CONDITIONS["all_real"], 1000 + i) for i in ids], HS, L.prepare)


def error(mode, th, D, geo): K._core.slipkf_mode(MODE[mode]); return 1000 * K.launch_rms(th, D, geo, True, threads=1)


def learn(what, where, j):
    OUT.mkdir(exist_ok=True); f = OUT / f"{what}_{where}_s{j}.json"; t = time.time(); K._core.slipkf_mode(MODE[what])
    if f.exists(): return
    if where == "sim": D, _, tr, va, _ = L.load("B", "all_real", 350)
    else: H = hits(where, "learn"); D = RD.build(H, (0.5,))[0]; tr = va = np.arange(len(H)); L.GEO = RD.GEO; L.BATCH = len(tr)
    v, on, r = L.learn(D, tr, va, "slip+mu", j, 200, 0.08, 1); th = {k: float(x) for k, x in K.to_params(v, on).items() if x}
    f.write_text(json.dumps(dict(train_mm=1000 * r["train_error"], at_bound=r["at_bound"], skipped=r["skipped_steps"], numbers=th)))
    print(f"{what} {where} start {j}: learning error {1000 * r['train_error']:.2f} mm, {len(th)} numbers, at a limit {r['at_bound']}, skipped {r['skipped_steps']} ({time.time() - t:.0f} s); " + ", ".join(f"{k} {th[k]:.3f}" for k in ("c_t", "rho_n", "rho_t", "mu_w", "mu_s", "e_wall", "s_m", "s0") if k in th), flush=True)


def check():
    q = ours("sim"); D = sim("C"); e = error("ours", q, D, GEO_SIM); a = error("assumed", q, D, GEO_SIM); print("C development, ours:", np.nanmean(e, 0).round(1), "(known 52.4 at 0.5 s); the same numbers, rolling assumed before every bounce:", np.nanmean(a, 0).round(1))
    for y, f in (("2026", T.NEW / "result.npz"), ("2025", Y5 / "result.npz")):
        D = RD.build(hits(y, "test"), HS)[0]; e = error("ours", ours(y), D, RD.GEO); z = np.load(f, allow_pickle=True); old = z["E|slip+mu"] if y == "2026" else z["E|ours"][z["kind"] == 0]; print(y, "largest difference to the locked result (mm):", f"{np.nanmax(np.abs(e - old)):.1e}")
    # the constants that our own law gives must give our own filter for a ball that rolls before the bounce and grips the wall (mu_w very high)
    c = K.ctypes.c_double; g = K.geometry(6.0, None); worst = 0
    for vx, vy in ((2.0, 0.0), (2.0, 1.5), (1.0, -2.0)):
        q0 = dict(a0=.2, k=.1, e_wall=.6, mu_s=.2, mu_w=50.); q1 = q0 | dict(c_t=5 / 7, rho_n=1 + 2 / 7 / .6, rho_t=-.4); P = []
        for m, q in ((0, q0), (1, q1), (2, q0)): K._core.slipkf_mode(m); s = np.array([5.5, 0., vx, vy, -vy, vx, 0., np.log(.2), 0.]); K._core.slipkf_move(K._p(s), c(1.0), 1000, K._p(K._th(q)), K._p(g), 1); P.append(s.copy())
        worst = max(worst, np.abs(P[0][:4] - P[1][:4]).max(), np.abs(P[0][:4] - P[2][:4]).max())
    print("one bounce of a rolling ball, our law against its own constants: largest difference of place (m) and speed (m/s)", f"{worst:.1e}")
    # derivative of the learned numbers against differences
    D, _, tr, va, _ = L.load("B", "all_real", 40); K._core.slipkf_mode(1); on = np.isin(K.NAMES, K.active(True, True, False)); v = L.start(1); g = K.loss_grad(v, on, D, GEO_SIM, True)[1]
    for i in np.flatnonzero(on):
        if K.NAMES[i] in ("c_t", "rho_n", "rho_t", "mu_s"): d = np.zeros(len(v)); d[i] = 1e-6; print(f"   derivative {K.NAMES[i]}: {g[i]:+.6e}, by differences {(K.loss_grad(v + d, on, D, GEO_SIM, True)[0] - K.loss_grad(v - d, on, D, GEO_SIM, True)[0]) / 2e-6:+.6e}")


def table():
    from scipy.stats import wilcoxon
    best = lambda w, y: min((read(OUT / f"{w}_{y}_s{j}.json") for j in range(3)), key=lambda r: r["train_mm"]); res = {}
    def boot(d, n=20000): d = d[np.isfinite(d)]; r = np.random.default_rng(7); m = np.concatenate([d[r.integers(0, len(d), (2000, len(d)))].mean(1) for _ in range(n // 2000)]); return d.mean(), *np.percentile(m, [2.5, 97.5])
    old = np.load(R / "experiments/review_2026-12-25/spinmem/cams.npz")
    for s in "CB":
        D = sim(s); E = {"ours": error("ours", ours("sim"), D, GEO_SIM)} | {w: error(w, best(w, "sim")["numbers"], D, GEO_SIM) for w in ("constant", "assumed")}; assert np.nanmax(np.abs(E["ours"] - old[f"all_real|{s}|keep"])) < 1e-6
        E |= {"forgets": old[f"all_real|{s}|forget"], "rolling": old[f"all_real|{s}|roll+mu"]}; print(f"\nSimulator {s}, development launches, realistic camera (mm at 0.2 / 0.5 / 1.0 s): " + "; ".join(f"{k} {np.nanmean(v, 0).round(1)}" for k, v in E.items()))
        for a, b in (("ours", "constant"), ("ours", "assumed"), ("constant", "forgets"), ("constant", "rolling")):
            d = E[a] - E[b]; x = d[np.isfinite(d[:, 1]), 1]; print(f"   {a} - {b}: " + "; ".join("%s s %+.1f [%+.1f, %+.1f]" % (h, *boot(d[:, i])) for i, h in enumerate(HS)) + f"; 0.5 s: better in {(x < 0).sum()} of {len(x)}, p = {wilcoxon(x, alternative='less').pvalue:.1e}")
        for k, v in E.items(): res[f"{s}|{k}"] = v
    for y in ("2026", "2025"):
        H = hits(y, "test"); m = np.array([h["match"] for h in H]); W = [RD.build(H, HS)[0]] + [RD.build(H, (0.5,), w)[0] for w in T.PARTS.values()]; f = lambda mode, th: np.concatenate([error(mode, th, d, RD.GEO) for d in W], 1); z = np.load((T.NEW if y == "2026" else Y5) / "result.npz", allow_pickle=True)
        u = slice(None) if y == "2026" else z["kind"] == 0; assert [str(x) for x in z["match"][u]] == list(m); E = {"ours": f("ours", ours(y))} | {w: f(w, best(w, y)["numbers"]) for w in ("constant", "assumed")}; q = z["E|roll+mu"] if y == "2026" else z["E|rolling"][u]
        assert np.nanmax(np.abs(E["ours"][:, :3] - (z["E|slip+mu"] if y == "2026" else z["E|ours"][u]))) < 1e-6; col = ["0.2 s", "0.5 s", "1.0 s", *T.PARTS]
        print(f"\nReal balls {y}, {len(H)} test hits (mm at {', '.join(col)}): rolling {np.nanmean(q, 0).round(1)}; " + "; ".join(f"{k} {np.nanmean(v, 0).round(1)}" for k, v in E.items()))
        for a, b in (("ours", "constant"), ("ours", "assumed")):
            for j, c in enumerate(col): r = T.compare(E[a][:, j], E[b][:, j], m); print(f"   {a} - {b}, {c}: {r['difference']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}], ours better in {r['matches_better']} of {r['matches']} matches")
        r = T.compare(E["constant"][:, 1], q[:, 1], m); print(f"   constant - rolling, 0.5 s: {r['difference']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}], {r['matches_better']} of {r['matches']} matches")
        for k, v in E.items(): res[f"{y}|{k}"] = v
        res[f"{y}|rolling"] = q; res[f"{y}|match"] = m
    np.savez_compressed(OUT / "result.npz", **res)
    for w in ("constant", "assumed"):
        for y in ("sim", "2026", "2025"): q = [read(OUT / f"{w}_{y}_s{j}.json") for j in range(3)]; print(f"{w}, learned on {y}: learning error {', '.join('%.1f' % r['train_mm'] for r in q)}; best start: " + ", ".join(f"{k} {v:.3g}" for k, v in min(q, key=lambda r: r["train_mm"])["numbers"].items()))


if A[0] == "check": check()
elif A[0] == "learn": learn(A[1], A[2], int(A[3]))
else: table()
