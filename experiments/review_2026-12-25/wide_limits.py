"""Real balls: do the limits of the learned numbers hold a filter back?  Learned again on the 90 old hits with much wider limits (same start as the locked numbers), tested on the 242 new hits.  Usage: wide_limits.py imm|imm+mu|roll+mu|slip+mu"""
import sys, json, time
import numpy as np
f = sys.argv[1]; sys.argv = sys.argv[:1]; sys.path[:0] = ["experiments/real_ball", "experiments", "."]
from real_data import load_hits, build, GEO
if f.startswith("imm"): import step_11a_learn_opponents
import step_10b_learn as S10, real_test as T
K = S10.K; S10.GEO = GEO; Q = json.loads(T.LOCKED.read_text()); H = load_hits(T.OLD); D = build(H, (0.5,))[0]; tr = np.arange(len(H)); S10.BATCH = len(tr); lo, hi = S10.LO.copy(), S10.HI.copy(); ix = K.NAMES.index
for n, a, b in (("beta", -.3, .4), ("e_wall", .05, .99), ("s0", 1e-3, 20.), ("q_mu", 1e-13, 100.), ("r_s", 1e-10, 20.), ("p0", 0., 1.), ("sigma", 1e-5, 1.), ("q", 1e-7, 500.), ("sig_b", 1e-5, 10.)):
    if n in K.NAMES: log = K.SPEC[n][0]; lo[ix(n)], hi[ix(n)] = (np.log(a), np.log(b)) if log else (a, b)
folder = "learned_imm" if f.startswith("imm") else "learned_v2"; j = min(range(3), key=lambda k: json.load(open(f"outputs/real_ball/{folder}/{f}_foldall_s{k}.json"))["train_error"]); old = json.load(open(f"outputs/real_ball/{folder}/{f}_foldall_s{j}.json"))
S10.LO, S10.HI = lo, hi; t = time.time(); v, on, r = S10.learn(D, tr, tr, f, j, 200, 0.08, 1); th = {k: float(x) for k, x in K.to_params(v, on).items()}; new = load_hits(T.NEW); m = {f: Q[f], "wide": Q[f] | {"numbers": {k: th[k] for k in Q[f]["numbers"]}}}; E = T.errors(new, m)[0]; z = np.load(T.NEW / "result.npz")
ch = {k: (round(Q[f]["numbers"][k], 4), round(th[k], 4)) for k in Q[f]["numbers"] if old["at_bound"] and k in old["at_bound"]}; print(f"{f}: learning error {1000 * old['train_error']:.2f} -> {1000 * r['train_error']:.2f} mm; numbers that were at a limit (locked, wide): {ch}; at a wide limit now: {r['at_bound']}; new hits 0.2/0.5/1.0 s: locked {np.round(np.nanmean(E[f], 0), 1)} -> wide {np.round(np.nanmean(E['wide'], 0), 1)} mm; same as the result file: {np.nanmax(np.abs(E[f] - z['E|' + f])):.1e} ({time.time() - t:.0f} s)")
