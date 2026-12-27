#!/usr/bin/env python3
"""Step 6, addition of 2026-12-24: a test for REPEATED pictures in front of the Kalman filters.

Problem   In the condition dropout_silent_noisy the camera sometimes shows the last position again (with fresh noise) and says that everything is fine.  The filters
          believe it and brake the ball in their mind.
Test      For every new detection z (time t) compare two explanations:
            new picture        z ~ N(prediction of the filter for t, its uncertainty + s^2 I)
            old picture again  z ~ N(last accepted detection, 2 s^2 I)
          s = noise of the camera, measured with a RESTING ball (no truth needed).  If the old picture is FACTOR times more likely than the new one, the detection is
          not used and the filter only predicts.  Bit-identical repeats were already ignored by all methods.
          The test is off while the filter itself is wrong: after a picture that did not agree with its forecast (99.9 % limit), until a picture agrees again.
          (Added after a look at launch 358 of the validation part of B: after a long gap the filter was 245 mm wrong, and then the good pictures looked "old".)
Same for  roll+mu, imm+mu and slip+mu; every filter uses its own prediction.
Numbers   those learned on B in the condition "noise" (same noise, no lost pictures): with the test the camera looks like a normal noisy camera.  Learning again
          with the test switched on ("relearn") changes slip+mu and roll+mu by less than 1 mm, but imm+mu gets 2 to 4 mm better ("fair", 2026-12-24).  So both versions
          are reported for all three filters: "(test)" and "(test, relearned)".  The networks sit on top of the first version.
FACTOR    10 for all filters, chosen on the validation launches of B ("choose", logs/step6_repeat_choose.log): lowest mean error over the three filters and the conditions
          dropout_silent_noisy, all_real and noise.  3 is the best for silent dropouts alone, but it costs 3 to 5 mm in all_real, where no picture repeats (on the
          development-test launches of C 5 to 7 mm; this is why the choice was made again).  A two-state model of the camera (live / frozen) was not better than 10.
Weakness  a slow ball at the start: the filter does not know the speed yet, its forecast is vague, and good pictures look "old" (launch 4: 14 -> 259 mm in all_real).
          Tried on the launches of B and not better on average: a warm-up time of 0.1 s, "closer to the old position than to the forecast", "must not fit the forecast".
  python3 experiments/step_13c_repeat_test.py noise                 camera noise of a resting ball for all conditions
  python3 experiments/step_13c_repeat_test.py relearn slip+mu       learn the numbers of a filter again with the test switched on
  python3 experiments/step_13c_repeat_test.py residual slip+mu      residual learner (step_11f_residual.py) on top of the filter with the test, 3 seeds
  python3 experiments/step_13c_repeat_test.py choose                error on the validation launches of B for several factors
  python3 experiments/step_13c_repeat_test.py eval C                test launches of C (or B, D): all conditions, with and without the test
  python3 experiments/step_13c_repeat_test.py fair                  silent dropouts: the numbers in use against the relearned ones, for all three filters
  python3 experiments/step_13c_repeat_test.py table
Output: outputs/step6_repeat/"""
import ctypes, json, math, sys, time
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
import step_11e_evaluate_all as EV, slipkf as K, immkf as I
from step_10c_table import boot
L, R, OUT, FACTOR, FILTERS, HARD = EV.L, EV.R, root / "outputs" / "step6_repeat", 10.0, ("roll+mu", "imm+mu", "slip+mu"), "dropout_silent_noisy"
_p, _d = K._p, ctypes.c_double


def camera_noise(recs):
    """Noise of the detections of a resting ball (standard deviation per axis, m): last second of every record, median over the launches.  No truth is used:
    a launch counts when its detections do not drift (the means of the two halves of this second agree within the noise)."""
    S = []
    for r in recs:
        t = r["t_capture"]; z = r["xy"][(t > t[-1] - 1.0) & r["valid"]]; n = len(z) // 2
        if n < 10: continue
        s = float(np.sqrt(z.var(0, ddof=1).mean()))
        if np.abs(z[:n].mean(0) - z[n:].mean(0)).max() <= 4 * s / math.sqrt(n) + 1e-6: S.append(s)
    return float(np.median(S)), len(S)


def make(m, num): return I.IMMKF(num) if m.startswith("imm") else K.SlipKF(num, L.FILTERS[m][0])


def predicted(f, dt):
    """Mean and covariance of the ball position after dt seconds without a new picture (the filter itself does not change)."""
    if isinstance(f, I.IMMKF):
        F = f.F.copy(); I._core.immkf_frame(_p(F), _d(dt), _p(np.zeros(2)), 0, _p(f.th), _p(f.ths), _p(f.geo)); n = (len(F) - 1) // 2; k = int((math.sqrt(1 + 4 * n) - 1) / 2); w = (1 - F[-1], F[-1])       # two modes: state (k), covariance (k, k)
        s = [F[j * n:j * n + 2] for j in (0, 1)]; C = [F[j * n + k:(j + 1) * n].reshape(k, k)[:2, :2] for j in (0, 1)]; mean = w[0] * s[0] + w[1] * s[1]; return mean, sum(w[j] * (C[j] + np.outer(s[j] - mean, s[j] - mean)) for j in (0, 1))
    S, P = f._S.copy(), f._P.copy(); K._core.slipkf_frame(_p(S), _p(P), _d(dt), _p(np.zeros(2)), 0, _p(f.th), _p(f.geo), f.slip, f.nsub); return S[:2], P[:2, :2]


def log_normal(e, a, b, c): D = a * c - b * b; return -0.5 * (math.log(D) + (c * e[0] * e[0] - 2 * b * e[0] * e[1] + a * e[1] * e[1]) / D)


def accept(rec, m, num, s, factor, fit=13.8):
    """valid flags of one record after the test.  fit: 99.9 % limit of the chi-square distribution with 2 degrees of freedom.  Only a filter that was right can say that a
    picture is old: the test is off after a picture that did not agree with the forecast, until a picture agrees again."""
    f = make(m, num); v = rec["valid"].copy(); last = None; r = s * s; limit = math.log(factor); right = False
    for k, (t, z) in enumerate(zip(rec["t_capture"], rec["xy"])):
        ok = bool(v[k])
        if ok and f._on and last is not None and not (z[0] == last[0] and z[1] == last[1]):
            x, C = predicted(f, float(t) - f.t); e, c = z - x, (C[0, 0] + r, C[0, 1], C[1, 1] + r)
            if right and log_normal(z - last, 2 * r, 0.0, 2 * r) - log_normal(e, *c) > limit: ok = v[k] = False
            else: right = (c[2] * e[0] * e[0] - 2 * c[1] * e[0] * e[1] + c[0] * e[1] * e[1]) / (c[0] * c[2] - c[1] * c[1]) <= fit
        f.update(float(t), z, ok)
        if ok: last = z
    return v


def cleaned(recs, m, num, s, factor): return [{**r, "valid": accept(r, m, num, s, factor)} for r in recs]
def rms(m, num, D): return 1000 * (I.launch_rms(num, D, L.GEO, False) if m.startswith("imm") else K.launch_rms(num, D, L.GEO, L.FILTERS[m][0]))
def records(s, cond, ids): return [L.apply_condition(L.CAM, np.load(root / "outputs" / L.SETS[s] / f"launch_{i:04d}.npz"), L.CONDITIONS[cond], 1000 + i) for i in ids]


def noise_table():
    p = OUT / "noise.json"
    if p.exists(): return json.loads(p.read_text())
    q = {c: camera_noise(records("B", c, L.SPLIT["train"]))[0] for c in L.CONDS}; p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(q)); return q


def numbers(m, cond): return EV.learned_filter("B", "noise" if cond == HARD else cond, m)                                  # with the test the hard camera is only a noisy one


def relearn(m, rounds=2, starts=3):
    """Round 0: the numbers in use.  Then twice: drop repeated pictures with the current numbers and learn on the rest; every round is judged with its own decisions."""
    if m.startswith("imm"): import step_11a_learn_opponents                       # switches step_10b_learn to the IMM; so only one filter per process
    s = noise_table()[HARD]; tr = [int(i) for i in np.random.default_rng(L.SEED).permutation(L.SPLIT["train"])]; ids = tr + L.SPLIT["val"]; recs = records("B", HARD, ids); a, b = np.arange(len(tr)), np.arange(len(tr), len(ids)); num = EV.learned_filter("B", "noise", m); log = []; n0 = K.make_data(recs, (0.5,), L.prepare)["count"]
    for k in range(rounds + 1):
        t = time.time(); C = cleaned(recs, m, num, s, FACTOR); D = K.make_data(C, (0.5,), L.prepare); assert (D["count"] == n0).all(), "the scored frames must stay the same"; e = rms(m, num, D)[:, 0]
        per = lambda f: float(np.mean([f(r, r["valid"] & ~c["valid"], np.hypot(*r["true_v"].T) >= 0.05).sum() for r, c in zip(recs, C)]))
        log.append(dict(round=k, train=float(np.nanmean(e[a])), val=float(np.nanmean(e[b])), repeats=per(lambda r, d, v: r["was_lost"] & r["valid"] & v), dropped_right=per(lambda r, d, v: d & r["was_lost"] & v), good=per(lambda r, d, v: ~r["was_lost"] & r["valid"] & v), dropped_wrong=per(lambda r, d, v: d & ~r["was_lost"] & v), numbers=num)); q = log[-1]
        print(f"{m} round {k}: error training {q['train']:.1f}, validation {q['val']:.1f} mm; ball in motion, per launch: {q['dropped_right']:.1f} of {q['repeats']:.1f} repeated pictures dropped, {q['dropped_wrong']:.1f} of {q['good']:.1f} good ones", end="", flush=True)
        if k < rounds:
            best = None
            for j in range(starts):
                v, on, r = L.learn(D, a, b, m, j, 200, 0.08, 1)
                if best is None or r["train_error"] < best[1]["train_error"]: best = (v, r)
            num = {n: float(x) for (n, x), o in zip(L.K.to_params(best[0], on).items(), on) if o}
        print(f" ({time.time() - t:.0f} s)", flush=True)
    (OUT / f"relearn_{HARD}_{m}.json").write_text(json.dumps(dict(filter=m, factor=FACTOR, noise=s, rounds=log)))


def residual(base):
    """Does learning still add something when the repeated pictures are recognised?  Same training as in step 4, but the filter and the records have the test."""
    num, s, raw = numbers(base, HARD), noise_table()[HARD], R.records; R.records = lambda *a: cleaned(raw(*a), base, num, s, FACTOR); R.pick = lambda *a: dict(numbers=num); R.OUT = OUT / "residual"; R.train("B", HARD, base, 3)


def choose():
    """Validation launches of B.  The factor with the lowest mean of all numbers of its column is used."""
    recs = {c: records("B", c, L.SPLIT["val"]) for c in (HARD, "noise", "all_real")}; q = noise_table()
    for c, r in recs.items():
        D = K.make_data(r, (0.5,), L.prepare)
        for m in FILTERS:
            num = numbers(m, c); print(f"{c:22s}{m:9s} no test {np.nanmean(rms(m, num, D)):5.1f} | " + " | ".join(f"factor {f:g}: {np.nanmean(rms(m, num, K.make_data(cleaned(r, m, num, q[c], f), (0.5,), L.prepare))):5.1f}" for f in (1, 3, 10, 30, 100)), flush=True)


def with_test(cond, recs):
    """{"<filter> (test)": error [launch][horizon] in mm} for the camera records of one condition; learned on B.  For silent dropouts also "(test, relearned)"."""
    s, out, n0 = max(noise_table()[cond], 1e-5), {}, K.make_data(recs, L.HS3, L.prepare)["count"]
    for m in FILTERS:
        for tag, num in [(" (test)", numbers(m, cond))] + ([(" (test, relearned)", relearned(m)["numbers"])] if cond == HARD else []):
            D = K.make_data(cleaned(recs, m, num, s, FACTOR), L.HS3, L.prepare); assert (D["count"] == n0).all(), "the scored frames must stay the same"; out[m + tag] = rms(m, num, D)
    return out


def residual_with_test(cond, recs):
    """The same for the residual learner on top of the filter with the test (mean of 3 seeds)."""
    out = {}
    for m in ("roll+mu", "slip+mu"):
        P = sorted((OUT / "residual").glob(f"B_{cond}_{m}_s?.pt"))
        if len(P) == 3: C = cleaned(recs, m, numbers(m, cond), noise_table()[cond], FACTOR); D = K.make_data(C, L.HS3, L.prepare); out[f"res({m}) (test)"] = np.mean([EV.launch_error(R.predict(p, C, D)[0], D) for p in P], 0)
    return out


def evaluate(te):
    ids = EV.test_ids(te, "test"); p = OUT / f"B_{te}_test.json"; out = json.loads(p.read_text()) if p.exists() else dict(ids=ids, factor=FACTOR, conditions={})
    for c in L.CONDS:
        recs = records(te, c, ids); D = K.make_data(recs, L.HS3, L.prepare); E = {m: e.tolist() for m, e in ({m: rms(m, EV.learned_filter("B", c, m), D) for m in FILTERS} | with_test(c, recs) | residual_with_test(c, recs)).items()}
        out["conditions"][c] = E; print(f"B -> {te} {c}: " + ", ".join(f"{k} {np.nanmean(np.array(v)[:, 1]):.1f}" for k, v in E.items()), flush=True); p.write_text(json.dumps(out))


def table():
    for te in "CBD":
        p = OUT / f"B_{te}_test.json"
        if not p.exists(): continue
        T = json.loads(p.read_text())["conditions"]; q = json.loads((root / "outputs" / "step4" / f"B_{te}_test.json").read_text())["conditions"]; f = lambda x: f"{x[0]:+.1f} [{x[1]:+.1f}, {x[2]:+.1f}]"
        print(f"\nLearned on B, tested on {te}: 0.5 s error in mm; (test) = with the test for repeated pictures, factor {FACTOR:g}")
        for c in L.CONDS:
            E = {k: np.array(v)[:, 1] for k, v in T[c].items()}; N = {m: np.mean([np.array(x)[:, 1] for x in q[c][m]], 0) for m in ("knet", "res(roll+mu)", "res(slip+mu)") if m in q[c]} | {k: v for k, v in E.items() if k.startswith("res(")}; b = "slip+mu (test)"
            print(f"  {c:22s}" + " | ".join(f"{m} {np.nanmean(E[m]):.1f} -> {np.nanmean(E[m + ' (test)']):.1f}" for m in FILTERS) + f" | effect on slip+mu {f(boot(E[b] - E['slip+mu']))} | slip+mu - roll+mu, both with test {f(boot(E[b] - E['roll+mu (test)']))} | "
                  + ", ".join(f"{m} {np.nanmean(x):.1f}, difference to slip+mu (test) {f(boot(x - E[b]))}" for m, x in N.items()))


def relearned(m): return min(json.loads((OUT / f"relearn_{HARD}_{m}.json").read_text())["rounds"], key=lambda q: q["train"])                # the round with the lowest TRAINING error


def fair():
    """Silent dropouts: every filter with the test, with the numbers in use and with its own best numbers of `relearn`.  Is one of the opponents treated badly?"""
    s = noise_table()[HARD]; f = lambda x: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*boot(x)); print("round with the lowest training error: " + ", ".join(f"{m} {relearned(m)['round']}" for m in FILTERS))
    for te in "CBD":
        ids = EV.test_ids(te, "test"); recs = records(te, HARD, ids); E = {}
        for m in FILTERS:
            for k, num in (("in use", numbers(m, HARD)), ("relearned", relearned(m)["numbers"])): E[m, k] = rms(m, num, K.make_data(cleaned(recs, m, num, s, FACTOR), L.HS3, L.prepare))[:, 1]
        (OUT / f"fair_B_{te}.json").write_text(json.dumps(dict(ids=ids, errors={f"{m}|{k}": e.tolist() for (m, k), e in E.items()})))
        print(f"B -> {te}: " + "; ".join(f"{m} {np.nanmean(E[m, 'in use']):.1f} -> {np.nanmean(E[m, 'relearned']):.1f} (median of the change {np.nanmedian(E[m, 'relearned'] - E[m, 'in use']):+.1f}, {int((np.abs(E[m, 'relearned'] - E[m, 'in use']) > 20).sum())} launches change by more than 20 mm)" for m in FILTERS))
        for k in ("in use", "relearned"): print(f"        {k:10s} slip+mu - roll+mu {f(E['slip+mu', k] - E['roll+mu', k])}; slip+mu - imm+mu {f(E['slip+mu', k] - E['imm+mu', k])}", flush=True)


if __name__ == "__main__":
    if ARGS[0] == "noise": print({c: round(1000 * v, 2) for c, v in noise_table().items()}, "mm, one sigma per axis")
    else: dict(relearn=lambda: relearn(ARGS[1]), residual=lambda: residual(ARGS[1]), choose=choose, fair=fair, eval=lambda: [evaluate(s) for s in ARGS[1].split(",")], table=table)[ARGS[0]]()
