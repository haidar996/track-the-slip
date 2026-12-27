"""Real golf balls start to roll at 0.58 to 0.6 of their first speed, a solid ball at 5/7 = 0.71.  Our filter has the solid ball built in.  Does it get better if it also learns the inertia?

RULES, written before the first run (2026-12-27); an analysis after the tests, on known hits:
  Filter : slip + mu with one more learned constant, the inertia factor I / (m r^2) (0.4 = solid, 0.67 = hollow), 17 constants.  Used in the sliding, in the start of the rolling and in the impact (addition "kap" of limits_2026-12-25/xkf).
  Learned: exactly as ours: on the 90 learning hits of 2026 and on the 40 of 2025, 200 steps, three starts, smallest learning error.
  Test   : test hits of both events (242 and 281), 0.5 s ahead, against our filter.  "Better" at an event if the one-sided Wilcoxon test gives p < 0.05 and the 95 % interval (bootstrap over matches) is below zero.
  Reported whatever comes out: errors, learned inertia of all starts, 0.2 and 1.0 s ahead.  The main filter of the paper stays as it is.
Usage: python3 -W ignore -B inertia.py learn 2026|2025 START      then      inertia.py table"""
import sys, json, time; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[2]; A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, str(R / "experiments/real_ball_2025"))
import test25 as Q, numpy as np
RD, T, X, S10, K = Q.RD, Q.T, Q.X, Q.S10, Q.K; import glob; OUT = R / "outputs/review_paper/inertia"; J = json.loads((Q.NEW / "result.json").read_text()); HS = (0.2, 0.5, 1.0)


def hits(y, part):
    if y == "2026": RD.OFFSET, RD.glob = 12.0, glob; return RD.load_hits(T.OLD if part == "learn" else T.NEW)
    RD.OFFSET, RD.glob = J["offset_mm"], Q.names(J["learning_matches" if part == "learn" else "test_matches"]); return RD.load_hits(Q.NEW)


def learn(y, j):
    H = hits(y, "learn"); D = RD.build(H, (0.5,))[0]; D["cam"] = np.zeros((len(H), 3)); f = X.switch("kap"); S10.GEO = RD.GEO; S10.BATCH = len(H); t = time.time(); tr = np.arange(len(H)); x, on, r = S10.learn(D, tr, tr, f, int(j), 200, 0.08, 1); th = {k: float(v) for k, v in K.to_params(x, on).items() if v}
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"{y}_s{j}.json").write_text(json.dumps(dict(train_mm=1000 * r["train_error"], at_bound=r["at_bound"], numbers=th))); print(f"{y} start {j}: {len(H)} hits, learning error {1000 * r['train_error']:.2f} mm, inertia factor {th['kap']:.3f}, {len(th)} constants, at a limit {r['at_bound']} ({time.time() - t:.0f} s)", flush=True)


def table():
    for y in ("2026", "2025"):
        S = [json.loads((OUT / f"{y}_s{j}.json").read_text()) for j in range(3)]; th = min(S, key=lambda r: r["train_mm"])["numbers"]; H = hits(y, "test"); D = RD.build(H, HS)[0]; D["cam"] = np.zeros((len(H), 3)); m = np.array([h["match"] for h in H])
        X.switch("kap"); a = 1000 * K.launch_rms(th, D, RD.GEO, True, threads=1); z = np.load((T.NEW if y == "2026" else Q.NEW) / "result.npz", allow_pickle=True); b = z["E|slip+mu"][:, :3] if y == "2026" else z["E|ours"][z["kind"] == 0]
        q0 = json.loads(Path(T.LOCKED).read_text())["slip+mu"]["numbers"] if y == "2026" else min((json.loads((Q.NEW / f"learned/none_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_mm"])["numbers"]
        c = 1000 * K.launch_rms(q0 | dict(kap=0.4), D, RD.GEO, True, threads=1); print(f"{y}, {len(H)} test hits; check: our constants with the solid ball given as a number: largest difference to the locked result {np.nanmax(np.abs(c - b)):.1e} mm"); print("   learned inertia factor (three starts):", ", ".join(f"{r['numbers']['kap']:.2f} (learning error {r['train_mm']:.1f} mm)" for r in S), "-> share of the first speed when it rolls:", ", ".join(f"{1 / (1 + r['numbers']['kap']):.2f}" for r in S))
        for i, h in enumerate(HS): r = T.compare(a[:, i], b[:, i], m); print(f"   {h} s: with learned inertia {np.nanmean(a[:, i]):.1f}, ours {np.nanmean(b[:, i]):.1f} mm, difference {r['difference']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}], p = {r['p']:.1e}, better in {r['matches_better']} of {r['matches']} matches" + ("   <- MAIN: " + ("BETTER" if r["p"] < .05 and r["high"] < 0 else "NOT SHOWN") if i == 1 else ""))


learn(*A[1:]) if A[0] == "learn" else table()
