"""Development on the LEARNING hits only: why does a network still improve our filter on real balls?  One candidate: the restitution differs from hit to hit (standard deviation 0.07), and the locked filter (+mu) does not know this
uncertainty.  The version +mu+e of the same program has it: at every impact the variance of the restitution enters the new speed away from the wall, so the first pictures after the wall count more.  It was never tried on real balls.
Learns slip+mu+E and roll+mu+E on all 90 (2026) or 40 (2025) learning hits, three starts, and prints the learning errors beside those of the locked filters.  No test hit is read.
Usage: restitution_real.py YEAR FILTER START | show"""
import sys, json, time, glob; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[2]; A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import numpy as np, slipkf as K, step_10b_learn as L, real_data as RD, real_test as T
OUT = R / "outputs/review_restitution"; Y5 = R / "outputs/real_ball_2025"; J = json.loads((Y5 / "result.json").read_text())


class names:
    def __init__(s, keep): s.keep = keep
    def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(s.keep) if (Path(p).parent / f"{k}.npz").exists()]


def learning_hits(y):
    if y == "2026": RD.OFFSET, RD.glob = 12.0, glob; return RD.load_hits(T.OLD)
    RD.OFFSET, RD.glob = J["offset_mm"], names(J["learning_matches"]); return RD.load_hits(Y5)


if A[0] == "show":
    q = json.loads(T.LOCKED.read_text()); print("2026 locked, learning error (mm):", {k: [round(x, 1) for x in q[k]["learning_error_mm"]] for k in ("roll", "roll+mu", "slip", "slip+mu")}); print("2025 locked:", {k: [round(json.loads((Y5 / f"learned/{f}_s{j}.json").read_text())["train_mm"], 1) for j in range(3)] for k, f in (("roll+mu", "roll"), ("slip+mu", "none"))})
    for f in sorted(OUT.glob("*.json")): r = json.loads(f.read_text()); print(f.stem, round(r["train_mm"], 2), r["at_bound"], {k: float(f"{v:.3g}") for k, v in r["numbers"].items() if k in ("sigma", "q", "sig_b", "e_wall", "mu_s", "mu_w", "s_E", "q_E", "sig_w", "q_w")})
else:
    y, f, j = A[0], A[1], int(A[2]); OUT.mkdir(exist_ok=True); p = OUT / f"{y}_{f}_s{j}.json"; t = time.time()
    if not p.exists():
        H = learning_hits(y); D = RD.build(H, (0.5,))[0]; tr = np.arange(len(H)); L.GEO = RD.GEO; L.BATCH = len(tr); v, on, r = L.learn(D, tr, tr, f, j, 200, 0.08, 1); th = {k: float(x) for k, x in K.to_params(v, on).items() if x}; p.write_text(json.dumps(dict(train_mm=1000 * r["train_error"], at_bound=r["at_bound"], numbers=th)))
        print(f"{y} {f} start {j}: learning error {1000 * r['train_error']:.2f} mm, at a limit {r['at_bound']} ({time.time() - t:.0f} s)", flush=True)
