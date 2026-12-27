"""Old matches only: do the limits of the learned numbers hold a filter back?  The same leave-one-match-out learning with wider limits (beta >= -0.3, s0 <= 20, r_s and q_mu lower), nothing saved in the project.  Usage: real_limits.py FILTER PART OF"""
import sys, json, time, os
import numpy as np
sys.path[:0] = ["experiments/real_ball", "experiments", "."]; f, part, of = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); sys.argv = sys.argv[:1]
from real_data import load_hits, build, GEO
if f.startswith("imm"):
    import step_11a_learn_opponents
import step_10b_learn as S10, real_learn as RL
K = S10.K; S10.GEO = GEO; OUT = "outputs/real_ball/" + ("learned_imm" if f.startswith("imm") else "learned_v2"); O = "experiments/review_2026-12-25/real_limits"; os.makedirs(O, exist_ok=True)
lo, hi = S10.LO.copy(), S10.HI.copy(); lo[K.NAMES.index("beta")] = -0.3; hi[K.NAMES.index("s0")] = np.log(20.0); lo[K.NAMES.index("q_mu")] = np.log(1e-12); lo[K.NAMES.index("e_wall")] = 0.05; hi[K.NAMES.index("beta")] = 0.4
if "r_s" in K.NAMES: lo[K.NAMES.index("r_s")] = np.log(1e-9)
H = load_hits(); D = build(H, (0.5,))[0]; D3 = build(H, (0.2, 0.5, 1.0))[0]; FO = RL.folds(H); todo = [(i, j) for i in FO for j in range(3)][part::of]; slip = S10.FILTERS[f][0]
for i, j in todo:
    # start only from the start that was used before (smallest learning error), so one run per fold is enough
    q = [json.load(open(f"{OUT}/{f}_fold{i}_s{k}.json")) for k in range(3)]; b = min(range(3), key=lambda k: q[k]["train_error"])
    if j != b: continue
    tr = np.setdiff1d(np.arange(len(H)), FO[i]); S10.BATCH = len(tr); S10.LO, S10.HI = lo, hi; t = time.time(); v, on, r = S10.learn(D, tr, tr, f, j, 200, 0.08, 1); th = K.to_params(v, on)
    json.dump(dict(fold=i, start=j, old=q[b]["train_error"], new=r["train_error"], at=r["at_bound"], beta=[q[b]["numbers"].get("beta"), th["beta"]], e_wall=[q[b]["numbers"]["e_wall"], th["e_wall"]], numbers={k: float(th[k]) for k, o in zip(K.NAMES, on) if o}, old_numbers=q[b]["numbers"]), open(f"{O}/{f}_{i}.json", "w"))
    print(f"{f:8s} without match {i:3s}: learning error {1000 * q[b]['train_error']:.2f} -> {1000 * r['train_error']:.2f} mm, beta {q[b]['numbers'].get('beta', 0):.3f} -> {th['beta']:.3f}, at a limit {r['at_bound']}, {time.time() - t:.0f} s", flush=True)
