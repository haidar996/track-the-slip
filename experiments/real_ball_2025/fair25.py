"""AFTER the evaluation, analyses and no tests, on RoboCup 2025.   fair25.py imm | best | table
imm    the IMM of the first real-ball test (roll + slide modes) learns on the same 40 hits as our filters
best   the rolling filter and the forgetting-free IMM learn on the 281 TEST hits themselves (unfair in their favour): is the law the limit, or only the learning?
table  all errors on the 281 test hits, and the sign-flip test with the match as the unit"""
import sys, json, itertools; sys.dont_write_bytecode = True; A = sys.argv[1:]; sys.argv = sys.argv[:1]
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import numpy as np, step_10b_learn as L, slipkf as K, real_data as RD, real_test as T
if A[0] == "imm" or A[0:2] == ["best", "imm"]: import step_11a_learn_opponents
import immkf as I
NEW = R / "outputs/real_ball_2025"; OUT = NEW / "fair"; OUT.mkdir(exist_ok=True); J = json.loads((NEW / "result.json").read_text())
class names:
    def __init__(s, keep): s.keep = keep
    def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(s.keep) if (Path(p).parent / f"{k}.npz").exists()]
def load(k): RD.OFFSET, RD.glob = J["offset_mm"], names(k); return RD.load_hits(NEW)
def learn(H, f, tag):
    D = RD.build(H, (0.5,))[0]; n = np.flatnonzero(D["count"][:, 0] > 0); L.GEO = RD.GEO; L.BATCH = len(n); M = L.K
    for j in range(3):
        p = OUT / f"{tag}_{f}_s{j}.json"
        if p.exists(): continue
        v, on, r = L.learn(D, n, n, f, j, 200, 0.08, 1); p.write_text(json.dumps(dict(train_mm=1000 * r["train_error"], hits=len(n), numbers={k: float(x) for k, x in M.to_params(v, on).items()}))); print(tag, f, j, round(1000 * r["train_error"], 1), flush=True)
best = lambda tag, f: min((json.loads((OUT / f"{tag}_{f}_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_mm"])
if A[0] == "imm": [learn(load(J["learning_matches"]), f, "own") for f in ("imm", "imm+mu")]
elif A[0] == "best": learn(load(J["test_matches"]), {"roll": "roll+mu", "imm": "imm+mu", "slip": "slip+mu"}[A[1]], "oracle")
else:
    z = np.load(NEW / "result.npz", allow_pickle=True); u = z["kind"] == 0; m = z["match"][u]; H = load(J["test_matches"]); assert [h["match"] for h in H] == list(m); D = [RD.build(H, T.HS)[0]] + [RD.build(H, (0.5,), w)[0] for w in T.PARTS.values()]; E = {n: np.concatenate([z["E|" + n][u], z["P|" + n][u]], 1) for n in ("rolling", "ours")}
    for t, f, n in (("own", "imm", "IMM"), ("own", "imm+mu", "IMM+mu"), ("oracle", "roll+mu", "rolling, learned on the test hits"), ("oracle", "imm+mu", "IMM+mu, learned on the test hits"), ("oracle", "slip+mu", "ours, learned on the test hits")):
        if (OUT / f"{t}_{f}_s2.json").exists(): q = best(t, f)["numbers"]; E[n] = np.concatenate([1000 * (I if "imm" in f else K).launch_rms(q, d, RD.GEO, f.startswith("slip"), threads=1) for d in D], 1)
    E["straight on"] = np.concatenate([1000 * RD.straight(H, T.HS)] + [1000 * RD.straight(H, (0.5,), w) for w in T.PARTS.values()], 1); print("mean error (mm) at 0.2 / 0.5 / 1.0 s |", ", ".join(T.PARTS)); [print(f"   {n:36s}", np.nanmean(e, 0).round(1), "numbers missing" if (~np.isfinite(e[:, 1])).sum() > 2 else "") for n, e in E.items()]
    for n in E:
        if n != "ours": r = T.compare(E["ours"][:, 1], E[n][:, 1], m); print(f"   ours against {n}: {r['difference']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}], {r['matches_better']} of {r['matches']} matches, better in {r['hits_better']} of {r['hits']}")
    d = np.array([np.nanmean((E["ours"] - E["rolling"])[m == x, 1]) for x in sorted(set(m))])
    print(f"match as the unit: {(d < 0).sum()} of {len(d)} means below zero; exact two-sided sign-flip p = {2 * 0.5 ** len(d) if (d < 0).all() else float('nan'):.1e}"); np.savez(OUT / "errors.npz", match=m, **E)
