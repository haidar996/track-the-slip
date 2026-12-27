"""Does the memory of the spin help on REAL balls, too?  (Review of the whole work, 2026-12-27; an analysis after the tests.)

Known before: a filter without memory, whose slip after a bounce is a learned constant share of the new speed (../constant_slip), is 8.0 mm worse than ours in simulator C but as good as ours on the 242 and 281 real test hits
(75.5 against 74.7 mm and 64.9 against 65.3 mm).  Reason: on these hits every ball rolls before the wall, so our own law gives nearly the same slip for every hit, and a constant can learn it.
The memory can only show its value on real balls that do NOT roll before the wall.  The filter for them is the extended one (hops, camera view, three starts with a frozen belief).

New filter "extended, constant slip": the extended filter, but the spin before a bounce is not used: speed along the wall times c_t, slip = rho_n (away from the wall) and rho_t (along it) times the new speed, hop = learned share of the
speed towards the wall.  23 learned numbers against 21.  Same learning hits (113 of 2026; 43 of 2025), same program, three starts, the lowest learning error counts.
Rules, written before the first learning run:
  1. MAIN: the 43 free balls of RoboCup 2026 that still slide before the wall (sliding_test_design.md), 0.5 s ahead: extended - extended with constant slip.  One-sided Wilcoxon p < 0.05 AND the 95 % interval (whole matches) below zero:
     "the memory helps on real balls that do not roll before the wall".  Else: "not shown".
  2. Described, no tests: 0.2 and 1.0 s; the 242 normal hits of 2026 and the 281 + 11 hits of 2025.
  3. Everything goes into the results, whatever comes out.
Usage: run.py check | learn 2026|2025 | table"""
import sys, json, shutil, time; sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent; R = HERE.parents[2]; A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, str(HERE))
import learn as X; K = X.K; assert "xkf_constant" in K.__file__
sys.path.insert(0, str(R / "experiments/real_ball_2025")); import test25 as Q, numpy as np
assert Q.K is K and Q.X is X; OUT = R / "outputs/review_constant_slip"; EXT, CON = "hop+bank+freeze", "hop+bank+freeze+constant"; old_switch = X.switch


def switch(v):
    c = v.endswith("+constant"); f = old_switch(v.removesuffix("+constant")); K._core.slipkf_mode(int(c))
    for n, g in (("c_t", "slip" if c else "roll"), ("mu_w", "off" if c else "slip"), ("rho_n", "slip" if c else "off"), ("rho_t", "slip" if c else "off")): K.SPEC[n] = (*K.SPEC[n][:4], g)
    return f


X.switch = switch; Q.V = {"extended": (EXT, True), "extended, constant slip": (CON, True)}
def folder(y):
    f = OUT / f"x_{y}"; f.mkdir(parents=True, exist_ok=True)
    for j in range(3): shutil.copy(Q.NEW / ("learned_2026" if y == "2026" else "learned") / f"{EXT}_s{j}.json", f)
    return f


def test_hits(y):
    """All hits of the test matches with kind 0 (normal) or 1 (free, still slides), as in the two evaluated tests."""
    if y == "2025": J = json.loads((Q.NEW / "result.json").read_text()); return *Q.hits(Q.NEW, J["test_matches"], J["offset_mm"], OUT / "tmp_2025")[:3], J["offset_mm"]
    k = sorted(p.stem for p in (Q.T.NEW / "fits").glob("2026-*.npz")); H, cam, kind, _ = Q.hits(Q.T.NEW, k, 12.0, OUT / "tmp_2026"); old = Q.old_hits(OUT / "tmp_old")[0]; ok = (kind == 0) | (Q.T.once(H, old) & (kind == 1)); return [h for h, x in zip(H, ok) if x], cam[ok], kind[ok], 12.0


def check():
    H, cam, kind, off = test_hits("2026"); Q.RD.OFFSET = off; f = folder("2026"); Q.V = {"extended": (EXT, True)}; E, _, bad = Q.errors(H, cam, {"": f}); a, b = np.load(R / "outputs/real_ball_sliding/result.npz")["extended"], np.load(R / "outputs/review_extended_2026/result.npz")["extended"]
    print(f"the copy with everything as tested: sliding balls {np.nanmax(np.abs(E['extended'][kind == 1] - a)):.1e} mm, normal hits {np.nanmax(np.abs(E['extended'][kind == 0] - b)):.1e} mm away from the stored results ({(kind == 1).sum()} and {(kind == 0).sum()} hits, not numbers {bad})")
    H, cam, kind, _ = Q.old_hits(OUT / "tmp_old"); D = Q.RD.build(H[:20], (0.5,))[0]; D["cam"] = cam[:20]; switch(CON); on = np.isin(K.NAMES, K.active(True, True, False)); v = Q.S10.start(1); g = K.loss_grad(v, on, D, Q.RD.GEO, True)[1]; print(on.sum(), "learned numbers:", " ".join(np.array(K.NAMES)[on]))
    for i in np.flatnonzero(on): d = np.zeros(len(v)); d[i] = 1e-6; n = (K.loss_grad(v + d, on, D, Q.RD.GEO, True)[0] - K.loss_grad(v - d, on, D, Q.RD.GEO, True)[0]) / 2e-6; print(f"   derivative {K.NAMES[i]:6s} {g[i]:+.6e}, by differences {n:+.6e}")


def learn(y):
    J = json.loads((Q.NEW / "result.json").read_text()); H, cam, kind = (Q.old_hits(OUT / "tmp_old") if y == "2026" else Q.hits(Q.NEW, J["learning_matches"], J["offset_mm"], OUT / "tmp_learn_2025"))[:3]; print(f"{y}: {(kind == 0).sum()} normal and {(kind > 0).sum()} further learning hits", flush=True); Q.learn(H, cam, kind, folder(y), f"{y}: ")


def table():
    store = {}
    for y in ("2026", "2025"):
        H, cam, kind, off = test_hits(y); Q.RD.OFFSET = off; m = np.array([h["match"] for h in H]); E, P, bad = Q.errors(H, cam, {"": folder(y)}); b = Q.best(folder(y), CON); print(f"\nRoboCup {y}; learning errors, constant slip: {[round(json.loads((folder(y) / f'{CON}_s{j}.json').read_text())['train_mm'], 1) for j in range(3)]}, extended: {[round(json.loads((folder(y) / f'{EXT}_s{j}.json').read_text())['train_mm'], 1) for j in range(3)]}; "
              + ", ".join(f"{k} {b['numbers'][k]:.2f}" for k in ("c_t", "rho_n", "rho_t", "hop", "e_wall", "mu_s")) + f"; not numbers {bad}")
        for k, t in ((1, "free balls that still slide before the wall"), (0, "normal hits")):
            w = kind == k; print(f"   {w.sum()} {t}, {len(set(m[w]))} matches: " + "; ".join(f"{n} {np.nanmean(e[w], 0).round(1)}" for n, e in E.items()) + " mm at 0.2 / 0.5 / 1.0 s")
            for j, h in enumerate(Q.HS): r = Q.compare(E["extended"][w, j], E["extended, constant slip"][w, j], m[w]); print(f"      extended - constant slip, {h} s: {r['difference']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}], p = {r['p']:.2g}, better in {r['hits_better']} of {r['hits']} balls, {r['matches_better']} of {r['matches']} matches" + (f"   <- MAIN: {'the memory helps' if r['p'] < .05 and r['high'] < 0 else 'NOT SHOWN'}" if (y, k, j) == ("2026", 1, 1) else ""))
        store |= {f"{y}|{n}": e for n, e in E.items()} | {f"{y}|kind": kind, f"{y}|match": m}
    np.savez_compressed(OUT / "result_x.npz", **store)


if A[0] == "check": check()
elif A[0] == "learn": learn(A[1])
else: table()
