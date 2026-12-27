#!/usr/bin/env python3
"""Step 8: the final test (test v2) on the launches of step_15a_make_final.py.  Rules: docs/protocol_v2.md.

  eval   errors of all methods on one set and one camera condition; every result file is written once and never overwritten
         python3 experiments/step_15b_final_test.py eval --name final --pair B_C --conds all_real
  stats  the primary test, the secondary tests with Holm, and all tables
         python3 experiments/step_15b_final_test.py stats --name final
  check  on the development launches (--name dev) the same code must repeat outputs/step4/B_C_test.json
Pairs: learned on _ tested on; B_C is the main one; B_A, B_B, B_D, C_C, A_A are reported as well.
Camera noise of launch i: seed 3 000 000 000 + 1 000 000 s + i with A = 1, B = 2, C = 3, D = 4 (Amendment 2); a rehearsal uses 2 900 000 000 + ...
Output: outputs/step8/<name>_<train>_<test>_<condition>.json, outputs/step8/<name>_stats.json, logs by the caller."""
import argparse, json, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
ARGV, sys.argv = sys.argv[1:], sys.argv[:1]
import step_11e_evaluate_all as EV
from step_10c_table import boot
from step_15a_make_final import noise_seed, guard, complete
from step_9f_make_d_records import free_of_box
import step_13c_repeat_test as RT
L, OUT = EV.L, root / "outputs" / "step8"; MAIN = "slip+mu"; WORST, LITTLE = 1000.0, 4.0          # mm: error of a forecast that is not a number; limit for "the network adds little" (protocol, section 3)
ROLL = dict(ideal="roll+mu+E", noise="roll+mu", all_real="roll+mu", all_plane="roll+mu", dropout_silent_noisy="roll")          # best rolling filter on the validation launches of B


def recordings(name, s, cond):
    """Launch numbers and camera records of set s.  D has no arm, but every method believes in the arm base: launches near it are left out."""
    if name == "dev": ids = EV.test_ids(s, "test"); return ids, EV.R.records(s, cond, ids)
    d = root / "outputs" / f"raw_60hz_{s.lower()}_{name}"; b = noise_seed(name, s); ids, R = [], []
    if name == "final": print(f"set {s}: {len(complete(name, s))} recordings, complete", flush=True)
    for p in sorted(d.glob("launch_????.npz")):
        raw, i = np.load(p), int(p.stem[-4:])
        if s == "D" and not free_of_box(raw["pos"]): continue
        ids.append(i); R.append(L.apply_condition(L.CAM, raw, L.CONDITIONS[cond], b + i))
    return ids, R


def evaluate(a):
    OUT.mkdir(exist_ok=True); train, test = a.pair.split("_")
    if a.name == "final": guard()
    for c in a.conds.split(","):
        p = OUT / f"{a.name}_{a.pair}_{c}.json"
        if p.exists(): print(f"{p.name} exists: the test is made only once"); continue
        ids, R = recordings(a.name, test, c); E = EV.evaluate(train, c, R); miss = [m for m in EV.ORDER if m not in E and not (m == "gru+1500" and train != "B")]
        if miss: assert a.name != "final", f"methods are missing: {miss}"; print(f"  not learned yet on {train}, {c}: {miss}")
        if train == "B" and c == "dropout_silent_noisy": E |= {m: [e] for m, e in (RT.with_test(c, R) | RT.residual_with_test(c, R)).items()}                 # with the test for repeated pictures (step_13c), only reported
        p.write_text(json.dumps(dict(train=train, test=test, cond=c, ids=ids, errors={m: [np.round(x, 6).tolist() for x in e] for m, e in E.items()}))); print(f"{a.name} {a.pair} {c}, {len(ids)} launches: " + ", ".join(f"{m} {np.nanmean([x[:, 1] for x in e]):.1f}" for m, e in E.items()), flush=True)


def load(name, pair, c):
    """{method: error [launch][horizon], seeds averaged}, launch numbers.  A launch without a scored frame is nan for every method.  When a method gives no number
    in a scored launch, the launch is not left out: it counts as WORST for this method (and seed)."""
    p = OUT / f"{name}_{pair}_{c}.json"
    if not p.exists(): return None, None
    J = json.loads(p.read_text()); A = {m: np.array(e, float) for m, e in J["errors"].items()}; scored = np.any([np.isfinite(e).any(0) for e in A.values()], 0)
    for m, e in A.items():
        bad = ~np.isfinite(e) & scored
        if bad.any(): print(f"  {pair} {c}, {m}: {int(bad.sum())} errors are not numbers and count as {WORST:.0f} mm"); e[bad] = WORST
    return {m: e.mean(0) for m, e in A.items()}, J["ids"]


def paired(d, seed=20270110):
    """Test of d < 0: one-sided Wilcoxon signed-rank test and 95 % bootstrap interval of the mean."""
    from scipy.stats import wilcoxon
    d = d[np.isfinite(d)]; m, lo, hi = boot(d, seed); return dict(n=len(d), mean=m, lo=lo, hi=hi, median=float(np.median(d)), better=int((d < 0).sum()), p=float(wilcoxon(d, alternative="less").pvalue))


def holm(P):
    """Adjusted p-values of the family P {name: p}."""
    o = sorted(P, key=P.get); out, worst = {}, 0.0
    for k, n in enumerate(o): worst = max(worst, min(1.0, (len(o) - k) * P[n])); out[n] = worst
    return out


def catch_test(name, cond="all_real", ref=ROLL["all_real"]):
    """Test 8, catch test (step_14a_catch.py): share of balls lifted out of their motion, slip filter against ref, mean of three draws of the camera noise per launch;
    exact one-sided sign-flip test over the launches."""
    import step_14a_catch as C, step_14b_catch_table as T
    C.NAME = name; F = {m: T.runs(cond)[m] for m in (MAIN, ref)}; rows = [C.results(f"true_{cond}")] + [C.results(f"B_{cond}_{f}") for m in F for f in F[m]]; k = len(F[MAIN]); assert k == len(F[ref]) == 3
    for r in rows: assert len({q["id"] for q in r}) == len(r), "catch test: a launch is there twice"
    true, *Q = ({r["id"]: float(C.caught(r)) for r in R} for R in rows); ids = [i for i in true if true[i]]
    if not ids or not all(set(ids) <= set(q) for q in Q): return None
    if name == "final": assert list(true) == complete(name, "C") and all(set(q) == set(ids) for q in Q), "catch test: the runs do not belong to the same launches"
    x, y = (np.mean([[q[i] for i in ids] for q in part], 0) for part in (Q[:k], Q[k:])); d = x - y; m, lo, hi = boot(100 * d, 20270110)
    return dict(n=len(ids), share=100 * x.mean(), share_ref=100 * y.mean(), mean=m, lo=lo, hi=hi, better=int((d > 1e-9).sum()), worse=int((d < -1e-9).sum()), p=T.flip(d, k, sides=1))


def stats(a):
    txt = lambda r: f"{r['mean']:+.1f} mm [{r['lo']:+.1f}, {r['hi']:+.1f}], better in {r['better']} of {r['n']}, p = {r['p']:.1e}"; out = {}
    E, ids = load(a.name, "B_C", "all_real"); assert E, "no result yet for the primary test"; r = out["primary"] = paired(E[MAIN][:, 1] - E[ROLL["all_real"]][:, 1]); ok = r["p"] < 0.05 and r["hi"] < 0
    print(f"PRIMARY  C, all_real, 0.5 s, learned on B: {MAIN} {np.nanmean(E[MAIN][:, 1]):.1f} mm, {ROLL['all_real']} {np.nanmean(E[ROLL['all_real']][:, 1]):.1f} mm; difference {txt(r)}  ->  {'CONFIRMED' if ok else 'NOT CONFIRMED'}")
    S = {f"C, {c}": ("B_C", c, ROLL[c]) for c in L.CONDS if c != "all_real"} | {"C, all_real, against KalmanNet": ("B_C", "all_real", "knet"), "B, all_real": ("B_B", "all_real", ROLL["all_real"]), "D, all_real": ("B_D", "all_real", ROLL["all_real"])}; R = {}
    for n, (pair, c, ref) in S.items():
        E, _ = load(a.name, pair, c)
        if E and ref in E: R[n] = paired(E[MAIN][:, 1] - E[ref][:, 1])
    k = catch_test(a.name); R |= {"catch test": k} if k else {}; H = holm({n: r["p"] for n, r in R.items()}); print(f"\nSECONDARY (Holm over the family of {len(R)}" + (")" if len(R) == 8 else "; the protocol has 8, so results are missing)"))
    for n, r in R.items():
        r["p_holm"] = H[n]
        if n == "catch test": print(f"  C, all_real, catch test            against {ROLL['all_real']:9s} lifted out of the motion {r['share']:.0f} % against {r['share_ref']:.0f} % of {r['n']} launches, {r['mean']:+.0f} points [{r['lo']:+.0f}, {r['hi']:+.0f}], better in {r['better']}, worse in {r['worse']}, p = {r['p']:.1e}, Holm {H[n]:.1e}  ->  {'confirmed' if H[n] < 0.05 and r['lo'] > 0 else 'not confirmed'}"); continue
        print(f"  {n:34s} against {S[n][2]:9s} {txt(r)}, Holm {H[n]:.1e}  ->  {'confirmed' if H[n] < 0.05 and r['hi'] < 0 else 'not confirmed'}")
    out["secondary"] = R; Q = out["network on the slip filter"] = {}; print(f"\nCLAIM C4, network on the slip filter minus slip filter, 0.5 s (little = the whole 95 % interval within +-{LITTLE:.0f} mm)")
    for pair in ("B_C", "B_B", "B_D"):
        for c in L.CONDS:
            E, _ = load(a.name, pair, c)
            for x in ("", " (test)"):
                if not E or f"res({MAIN}){x}" not in E: continue
                d = E[f"res({MAIN}){x}"][:, 1] - E[MAIN + x][:, 1]; m, lo, hi = boot(d[np.isfinite(d)], 20270110); Q[f"{pair} {c}{x}"] = dict(mean=m, lo=lo, hi=hi, little=bool(-LITTLE < lo and hi < LITTLE)); print(f"  {pair[2]}, {c + x:32s} {m:+5.1f} mm [{lo:+.1f}, {hi:+.1f}]  ->  {'little' if -LITTLE < lo and hi < LITTLE else 'NOT little'}")
    print("\nALWAYS REPORTED: mean error in mm at 0.5 s (0.2 / 1.0 s); networks: mean of 3 seeds")
    for pair in ("B_C", "B_B", "B_D", "B_A", "C_C", "A_A"):
        T = {c: load(a.name, pair, c) for c in L.CONDS}; T = {c: e for c, e in T.items() if e[0]}
        if not T: continue
        c0 = next(iter(T)); n = len(T[c0][1]); print(f"\n  learned on {pair[0]}, tested on {pair[2]}: {n} launches, " + ", ".join(f"{c}: {int(np.isfinite(e[0][MAIN][:, 1]).sum())} scored" for c, e in T.items())); print("  " + "method".ljust(28) + "".join(c.rjust(25) for c in T))
        for m in EV.ORDER + [f"{x} (test)" for x in (*RT.FILTERS, "res(roll+mu)", "res(slip+mu)")] + [f"{x} (test, relearned)" for x in RT.FILTERS]:
            if any(m in e[0] for e in T.values()): print("  " + m.ljust(28) + "".join(("{:.1f} ({:.1f} / {:.1f})".format(*np.nanmean(e[0][m], 0)[[1, 0, 2]]) if m in e[0] else "-").rjust(25) for e in T.values()))
    (OUT / f"{a.name}_stats.json").write_text(json.dumps(out, indent=1))


def check(a):
    J = json.loads((root / "outputs/step4/B_C_test.json").read_text())
    for c in ("ideal", "all_real"):
        ids, R = recordings("dev", "C", c); E = EV.evaluate("B", c, R, ["roll+mu", "slip+mu", "imm", "knet", "gru", "res(slip+mu)"]); w = max(np.nanmax(np.abs(np.array(E[m]) - np.array(J["conditions"][c][m], float))) for m in E); print(f"  {c}: {len(ids)} launches, same launches {ids == J['ids']}, {len(E)} methods, largest difference to step 4: {w:.1e} mm")
    print("  Holm of 0.01, 0.04, 0.03:", holm(dict(a=.01, b=.04, c=.03)), "(by hand: 0.03, 0.06, 0.06)"); d = np.random.default_rng(0).normal(-1, 5, 200); r = paired(d); print(f"  paired test of 200 numbers around -1: mean {r['mean']:.2f}, interval [{r['lo']:.2f}, {r['hi']:.2f}], p {r['p']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=("eval", "stats", "check")); ap.add_argument("--name", default="dev"); ap.add_argument("--pair", default="B_C"); ap.add_argument("--conds", default=",".join(L.CONDS)); a = ap.parse_args(ARGV); dict(eval=evaluate, stats=stats, check=check)[a.what](a)
