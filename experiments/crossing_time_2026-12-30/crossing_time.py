"""An error in the programs of all our filters, found on 2026-12-30 (one forecast of the slip sweep was wrong by 5.7 m), and its effect.  Analysis after the tests; nothing is learned, no locked file is changed.

THE ERROR.  After every step the programs ask: is the ball behind a wall, and does it move towards it?  Then the time since the crossing is distance behind the wall / speed towards it.  This is right if the ball crossed the wall within the step.
But a measurement can put the estimate behind the wall (by the camera noise, or because the wall is not exactly where we assume it).  If the speed towards the wall is then almost zero, this time becomes seconds instead of milliseconds.  The ball is moved
back by (old speed x time) and forward by (new speed x time); along the wall both speeds differ (friction), so it is shifted along the wall, sometimes by metres.
THE CORRECTION.  The time since the crossing is at most the step:  tau = min(tau, h).
All filters share this line (rolling, IMM, forgets the spin, constant slip, ours, extended), so the program loads each original program as it is ("original", must give the stored errors) and a copy with the correction ("limited"), both with the published constants.

Run from ball_estimation/:  python3 -W ignore -B experiments/crossing_time_2026-12-30/crossing_time.py PART     PART = main | imm | forgets | extended | sim | single  (one process each), then   ... table"""
import os; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import sys, json; sys.dont_write_bytecode = True; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; OUT = R / "outputs/crossing_time"; OUT.mkdir(parents=True, exist_ok=True); HS = (0.2, 0.5, 1.0); read = lambda p: json.loads(Path(p).read_text()); LINE = "T tau = (s[a] * sig - g.L) / (s[2 + a] * sig);"; Y5 = R / "outputs/real_ball_2025"
best = lambda pat, key: min((read(str(pat).format(j)) for j in range(3)), key=lambda r: r[key])["numbers"]
def use(*p): sys.path[:0] = [str(R / q) for q in p]


def limited(M, name):
    """The core of module M, compiled from a copy with the correction."""
    d = OUT / "programs" / name / ("a/b/c" if name == "extended" else ""); d.mkdir(parents=True, exist_ok=True); n = 0          # a/b/c: this program compiles into a folder that is counted from its own place
    for f in ("slipkf_core.cpp", "immkf_core.cpp"):
        p = Path(M.__file__).with_name(f)
        if not p.exists(): continue
        s = p.read_text(); n += s.count(LINE); s = s.replace(LINE, LINE + " if (val(tau) > h) tau = T(h);")
        if not (d / f).exists() or (d / f).read_text() != s: (d / f).write_text(s)
    assert n == 1, n; old, M.__file__ = M.__file__, str(d / Path(M.__file__).name); core = M._load_core(); M.__file__ = old; return core


def both(M, name, run):
    """run() with the original core and with the limited one."""
    old = M._core; a = run(); M._core = limited(M, name); b = run(); M._core = old; return a, b


def real_hits(y, RD):
    """The known test hits of one event, as in the published analyses (path_fit.event)."""
    import glob as G; J = read(Y5 / "result.json")
    if y == "2026": RD.OFFSET, RD.glob = 12.0, G; return RD.load_hits(R / "outputs/real_ball_test")
    class names:
        def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(J["test_matches"]) if (Path(p).parent / f"{k}.npz").exists()]
    RD.OFFSET, RD.glob = J["offset_mm"], names(); return RD.load_hits(Y5)


STORED = np.load(R / "outputs/all_methods/real.npz", allow_pickle=True)
def same(y, k, e): d = float(np.nanmax(np.abs(e[:, 1] - STORED[f"{y}|{k}"][:, 1]))); assert d < 1e-6, (y, k, d)
def save(part, Z): np.savez_compressed(OUT / f"{part}.npz", **Z); print(part, "done")


if ARG[0] == "main":                                           # rolling, ours, constant slip, and the 12 values of the sweep
    use("experiments/slip_sweep_2026-12-29"); sys.argv = ["sweep.py", "none"]; import sweep as W; K, RD, T = W.K, W.RD, W.T; Z = {}
    for y in ("2026", "2025"):
        H, TH = W.Q.event(y, "test"); D = [RD.build(H, HS)[0], RD.build(H, (0.5,), T.PARTS["after the hit"])[0]]; J = {k: (TH[{"ours": "slip"}.get(k, k)], k != "rolling", int(k == "constant")) for k in ("rolling", "ours", "constant")} | {f"slip {x:.2f}": (best(R / f"outputs/slip_sweep/{y}_{x:.2f}_s{{}}.json", "train_error"), True, 1) for x in W.X}
        def run():
            E = {}
            for k, (th, slip, mode) in J.items(): (W.constant if mode else lambda: W.LP.setup("slip"))(); K._core.slipkf_place(1); K._core.slipkf_mode(mode); E[k] = np.concatenate([1000 * K.launch_rms(th, d, RD.GEO, slip, threads=1) for d in D], 1)
            return E
        a, b = both(K, "main", run); [same(y, k, a[k]) for k in ("rolling", "ours", "constant")]; assert np.nanmax(np.abs(np.array([a[f"slip {x:.2f}"][:, 1] for x in W.X]) - np.load(R / "outputs/slip_sweep/result.npz", allow_pickle=True)[f"{y}|errors"][:, :, 1])) < 1e-6
        Z |= {f"{y}|{k}|{n}": e[k] for n, e in (("original", a), ("limited", b)) for k in J}
    save("main", Z)

if ARG[0] == "single":                                         # the forecast that led to the error: every forecast of the hit with the largest error of the sweep
    use("experiments/slip_sweep_2026-12-29"); sys.argv = ["sweep.py", "none"]; import sweep as W; K, RD = W.K, W.RD; E = np.load(R / "outputs/slip_sweep/result.npz", allow_pickle=True)["2026|errors"][:, :, 1]; i, h = np.unravel_index(np.nanargmax(E), E.shape); x = W.X[i]
    H, _ = W.Q.event("2026", "test"); D, when = RD.build([H[h]], (0.5,)); ok = D["ok"].copy(); th = best(R / f"outputs/slip_sweep/2026_{x:.2f}_s{{}}.json", "train_error"); n = np.flatnonzero(ok[:, 0])
    def run():
        W.constant(); K._core.slipkf_place(1); out = []
        for j in n: o = np.zeros_like(ok); o[j] = 1; out.append(float(1000 * K.launch_rms(th, D | dict(ok=np.ascontiguousarray(o), count=np.array([[1]])), RD.GEO, True, threads=1)[0, 0]))
        return out
    a, b = both(K, "main", run); j = int(np.argmax(a)); (OUT / "single.json").write_text(json.dumps(dict(slip=x, hit=int(h), hit_error=float(E[i, h]), forecasts=len(n), time_after_hit=float(when[0][n[j]]), tested=a[j], corrected=b[j], next_largest_tested=sorted(a)[-2]), indent=1)); print((OUT / "single.json").read_text())

if ARG[0] in ("imm", "forgets"):
    if ARG[0] == "forgets": use("experiments/review_2026-12-25/spinmem")
    else: use(".")
    import slipkf as K; assert ("spinmem" in K.__file__) == (ARG[0] == "forgets"); sys.path[1:1] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
    import real_data as RD, real_test as T; Z = {}; S = R / "experiments/review_2026-12-25/spinmem"
    if ARG[0] == "imm": import immkf as M; TH = {"2026": read(T.LOCKED)["imm+mu"]["numbers"], "2025": best(Y5 / "fair/own_imm+mu_s{}.json", "train_mm")}
    else: M = K; q = read(S / "real_forget.json"); TH = {"2026": q.get("numbers", q), "2025": best(Y5 / "memory/forgets_s{}.json", "train_mm")}
    for y in ("2026", "2025"):
        H = real_hits(y, RD); D = RD.build(H, HS)[0]; a, b = both(M, ARG[0], lambda: 1000 * M.launch_rms(TH[y], D, RD.GEO, ARG[0] == "forgets", threads=1)); same(y, ARG[0], a); Z |= {f"{y}|{ARG[0]}|original": a, f"{y}|{ARG[0]}|limited": b}
    save(ARG[0], Z)

if ARG[0] == "extended":
    use("experiments/real_ball_2025"); import test25 as Q, shutil; Z = {}; Q.V = {"extended": Q.V["extended"]}; tmp = OUT / "tmp"
    for y in ("2026", "2025"):
        if y == "2026": f = Q.T.NEW; H, cam, kind, _ = Q.hits(f, sorted(p.stem for p in (f / "fits").glob("2026-*.npz")), 12.0, tmp); off, sets = 12.0, Q.NEW / "learned_2026"
        else: J = read(Q.NEW / "result.json"); off, sets = J["offset_mm"], Q.NEW / "learned"; H, cam, kind, _ = Q.hits(Q.NEW, J["test_matches"], off, tmp)
        H = [h for h, x in zip(H, kind) if x == 0]; cam = cam[kind == 0]; Q.RD.OFFSET = off; a, b = both(Q.K, "extended", lambda: Q.errors(H, cam, {"": sets})[0]["extended"]); same(y, "extended", a); Z |= {f"{y}|extended|original": a, f"{y}|extended|limited": b}
    shutil.rmtree(tmp, ignore_errors=True); save("extended", Z)

if ARG[0] == "sim":                                            # the 150 known development launches of simulator C, five cameras; constants learned on B
    use("experiments/review_7_2026-12-29"); import slipkf as K; sys.path[1:1] = [str(R / "experiments"), str(R)]; import step_10b_learn as S; assert S.K is K; Z = {}
    for c in S.CONDS:
        D, D3, tr, va, te = S.load("C", c, 1); ids = np.r_[va, te]; q = {f: best(R / f"outputs/step3/B_{c}/{f}_s{{}}.json", "train_error") for f in ("roll+mu", "slip+mu")}; J = {"rolling": (q["roll+mu"], False, 0), "ours": (q["slip+mu"], True, 0)}
        J["constant"] = (best(R / ("outputs/review_constant_slip/constant_sim_s{}.json" if c == "all_real" else f"outputs/review_constant_slip/constant_sim_{c}_s{{}}.json"), "train_mm"), True, 1)
        def run():
            E = {}
            for k, (th, slip, mode) in J.items(): K._core.slipkf_mode(mode); K._core.slipkf_place(1); E[k] = 1000 * K.launch_rms(th, D3, S.GEO, slip, ids=ids, threads=1)
            return E
        a, b = both(K, "main", run); Z |= {f"{c}|{k}|{n}": e[k] for n, e in (("original", a), ("limited", b)) for k in J}
    save("sim", Z)

if ARG[0] == "table":
    use("experiments/slip_sweep_2026-12-29"); sys.argv = ["sweep.py", "none"]; import sweep as W; T, X = W.T, W.X; Z = {}; [Z.update({k: v for k, v in np.load(OUT / f"{p}.npz").items()}) for p in ("main", "imm", "forgets", "extended", "sim")]; J = {}
    keep = ("difference", "low", "high"); cmp = lambda a, b, m: {k: float(T.compare(a, b, m)[k]) for k in keep} | {"matches_better": int(T.compare(a, b, m)["matches_better"])}; show = lambda q: f"{q['difference']:+.2f} [{q['low']:+.2f}, {q['high']:+.2f}]"; pic = read(R / "outputs/all_methods/slip_amount.json")
    for y in ("2026", "2025"):
        m = STORED[f"{y}|match"]; J[y] = o = dict(filters={}, against_rolling={}, ours_against={}, sweep={}); print(f"===== RoboCup {y}, {len(m)} hits.  Mean error 0.2 / 0.5 / 1.0 s ahead, original -> limited")
        for k in ("rolling", "imm", "forgets", "constant", "ours", "extended"):
            a, b = (Z[f"{y}|{k}|{n}"] for n in ("original", "limited")); d = b[:, 1] - a[:, 1]; o["filters"][k] = dict(original=np.nanmean(a[:, :3], 0).tolist(), limited=np.nanmean(b[:, :3], 0).tolist(), changed=int((np.abs(d) > 1).sum()), largest=float(np.nanmax(np.abs(d))))
            print(f"   {k:9s}" + "   ".join(f"{u:6.2f} -> {v:6.2f}" for u, v in zip(np.nanmean(a, 0)[:3], np.nanmean(b, 0)[:3])) + f"   hits changed by more than 1 mm (0.5 s): {(np.abs(d) > 1).sum()}, largest {np.nanmax(np.abs(d)):.1f} mm")
        for n in ("original", "limited"):
            e = {k: Z[f"{y}|{k}|{n}"][:, 1] for k in o["filters"]}; o["against_rolling"][n] = {k: cmp(e[k], e["rolling"], m) for k in e if k != "rolling"}; o["ours_against"][n] = {k: cmp(e["ours"], e[k], m) for k in ("imm", "forgets", "constant")}; g = np.nanmean(e["forgets"] - e["ours"]) / np.nanmean(e["rolling"] - e["ours"]); o.setdefault("lost_by_forgetting", {})[n] = float(g)
            print(f"   {n:9s} minus rolling: " + "; ".join(f"{k} {show(q)}" for k, q in o["against_rolling"][n].items())); print(f"             ours minus: " + "; ".join(f"{k} {show(q)}" for k, q in o["ours_against"][n].items()) + f"; gain lost by forgetting {100 * g:.0f} %")
            for w, c in (("all", 1), ("after", 3)):
                E = np.array([Z[f"{y}|slip {x:.2f}|{n}"][:, c] for x in X]); L = Z[f"{y}|constant|{n}"][:, c]; b, place = W.lowest(E, m); q = o["sweep"][f"{n}, {w}"] = dict(slip=X, mean=[float(np.nanmean(v)) for v in E], learned=float(np.nanmean(L)), against_learned=[cmp(v, L, m) for v in E], lowest=X[b], lowest_interval=place, lowest_against={str(x): cmp(E[b], E[X.index(x)], m) for x in (0.0, 1.0, 3.0)})
                q["not_clearly_worse"] = [x for x, r in zip(X, q["against_learned"]) if r["low"] <= 0]; lo, _, hi = pic[y]["balls"]; q["valley"] = all(r["high"] < 0 for r in q["lowest_against"].values()); q["fits_pictures"] = bool(place[0] <= hi and place[1] >= lo)
                print(f"   sweep, {n}, {'all forecasts' if w == 'all' else 'after the hit'}: " + " ".join(f"{x:.2f}:{v:.1f}" for x, v in zip(X, q["mean"])) + f" | learned {q['learned']:.1f} | lowest {X[b]:.2f} {place} | lowest minus 0 / 1 / 3: " + " / ".join(show(r) for r in q["lowest_against"].values()) + f" | not clearly worse {q['not_clearly_worse']} | rules {q['valley']}, {q['fits_pictures']}")
            one = Z[f"{y}|slip 1.00|{n}"][:, 1]; o.setdefault("forgets_against_1", {})[n] = cmp(e["forgets"], one, m); o.setdefault("rolling_against_0", {})[n] = cmp(e["rolling"], Z[f"{y}|slip 0.00|{n}"][:, 1], m); o.setdefault("one_against_learned", {})[n] = cmp(one, e["constant"], m); print(f"             forgets minus slip fixed at 1.0: {show(o['forgets_against_1'][n])}; slip fixed at 1.0 minus learned constant: {show(o['one_against_learned'][n])}; rolling minus slip fixed at 0: {show(o['rolling_against_0'][n])}")
    print("===== The filter that forgets the spin lets the ball slide with its full new speed away from the wall AND along it.  Against slip fixed at 1.0 only away from the wall, by the angle between path and normal (outputs/review_6/when_*.npz)")
    for y in ("2026", "2025"):
        w = np.load(R / f"outputs/review_6/when_{y}.npz", allow_pickle=True); g, m = w["angle"], STORED[f"{y}|match"]; assert list(w["match"]) == list(m); J[y]["by_angle"] = {}; J[y]["median"] = {n: [float(np.nanmedian(Z[f"{y}|slip {x:.2f}|{n}"][:, 1])) for x in X] for n in ("original", "limited")}
        for n in ("original", "limited"):
            f, one, L = (Z[f"{y}|{k}|{n}"][:, 1] for k in ("forgets", "slip 1.00", "constant")); J[y].setdefault("part_away", {})[n] = float(np.nanmean(one - L) / np.nanmean(f - L)); print(f"   {y} {n:9s} median error of the sweep: " + " ".join(f"{x:.2f}:{v:.1f}" for x, v in zip(X, J[y]["median"][n])) + f"; part of the loss (against the learned constant) that comes from the slip away from the wall: {100 * J[y]['part_away'][n]:.0f} %")
            for a, b in ((0, 20), (20, 45), (45, 91)): s = (g >= a) & (g < b); q = J[y]["by_angle"][f"{n}, {a}"] = dict(hits=int((s & np.isfinite(f)).sum()), forgets_against_1=cmp(f[s], one[s], m[s]), one_against_learned=cmp(one[s], L[s], m[s])); print(f"      {a:2d} to {b} degrees, {q['hits']:3d} hits: forgets minus slip fixed at 1.0 {show(q['forgets_against_1'])};  slip fixed at 1.0 minus learned {show(q['one_against_learned'])}")
    J["sim"] = {}; print("===== Simulator C, 150 development launches, 0.5 s ahead, original -> limited")
    for c in ("ideal", "noise", "all_real", "all_plane", "dropout_silent_noisy"):
        q = J["sim"][c] = {k: dict(original=float(np.nanmean(Z[f"{c}|{k}|original"][:, 1])), limited=float(np.nanmean(Z[f"{c}|{k}|limited"][:, 1])), largest=float(np.nanmax(np.abs(Z[f"{c}|{k}|limited"][:, 1] - Z[f"{c}|{k}|original"][:, 1])))) for k in ("rolling", "ours", "constant")}; print(f"   {c:21s}" + "   ".join(f"{k} {v['original']:.2f} -> {v['limited']:.2f} (largest {v['largest']:.1f})" for k, v in q.items()) + f"   gain {q['ours']['original'] - q['rolling']['original']:+.2f} -> {q['ours']['limited'] - q['rolling']['limited']:+.2f}; ours minus constant {q['ours']['original'] - q['constant']['original']:+.2f} -> {q['ours']['limited'] - q['constant']['limited']:+.2f}")
    (OUT / "result.json").write_text(json.dumps(J, indent=1))
