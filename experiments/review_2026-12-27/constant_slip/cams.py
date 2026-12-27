"""The filter with a learned constant slip (run.py) for all five cameras and the simulators B, C and D, so that it stands beside "forgets", "keeps" and "learns" of review_2026-12-25/spinmem/cams.py under the same conditions.
Written after the result with the realistic camera on C (ours - constant: -8.0 mm [-11.5, -5.0]); nothing is chosen here, everything is reported.  Same learning program, launches, batches and starts.
Usage (from ball_estimation/): cams.py learn COND START | table"""
import sys, json, time; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[3]; S = Path(__file__).resolve().parent; A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, str(S))
import slipkf as K; assert "constant_slip" in K.__file__
import numpy as np
for n, g in (("c_t", "all"), ("mu_w", "off"), ("rho_n", "all"), ("rho_t", "all")): K.SPEC[n] = (*K.SPEC[n][:4], g)
sys.path[:0] = [str(R / "experiments"), str(R)]
import step_10b_learn as L
assert L.K is K; OUT = R / "outputs/review_constant_slip"; K._core.slipkf_mode(1); L.SETS["D"] = "raw_60hz_d_dev"; free_of_box = json.loads((R / "outputs/raw_60hz_d_dev_computed/free_of_box.json").read_text()); HS = (0.2, 0.5, 1.0)
ids = lambda s: [i for i in L.SPLIT["val"] + L.SPLIT["test"] if s != "D" or i in free_of_box]; file = lambda c, j: OUT / (f"constant_sim_s{j}.json" if c == "all_real" else f"constant_sim_{c}_s{j}.json")
if A[0] == "learn":
    c, j = A[1], int(A[2]); f = file(c, j); t = time.time()
    if not f.exists():
        D, _, tr, va, _ = L.load("B", c, 350); v, on, r = L.learn(D, tr, va, "slip+mu", j, 200, 0.08, 1); th = {k: float(x) for k, x in K.to_params(v, on).items() if x}; f.write_text(json.dumps(dict(train_mm=1000 * r["train_error"], at_bound=r["at_bound"], skipped=r["skipped_steps"], numbers=th)))
        print(f"constant {c} start {j}: learning error {1000 * r['train_error']:.2f} mm, at a limit {r['at_bound']} ({time.time() - t:.0f} s); c_t {th['c_t']:.3f}, rho_n {th['rho_n']:.3f}, rho_t {th['rho_t']:.3f}", flush=True)
else:
    from scipy.stats import wilcoxon
    old = np.load(R / "experiments/review_2026-12-25/spinmem/cams.npz"); E = {}; won = met = 0
    def boot(d, n=20000): d = d[np.isfinite(d)]; r = np.random.default_rng(7); m = np.concatenate([d[r.integers(0, len(d), (2000, len(d)))].mean(1) for _ in range(n // 2000)]); return d.mean(), *np.percentile(m, [2.5, 97.5])
    for c in L.CONDS:
        q = [json.loads(file(c, j).read_text()) for j in range(3)]; b = min(q, key=lambda r: r["train_mm"])["numbers"]; print(f"{c}: learning errors {[round(r['train_mm'], 1) for r in q]}; best: c_t {b['c_t']:.2f}, rho_n {b['rho_n']:.2f}, rho_t {b['rho_t']:.2f}")
        for s in "BCD":
            D = K.make_data([L.apply_condition(L.CAM, np.load(R / f"outputs/{L.SETS[s]}/launch_{i:04d}.npz"), L.CONDITIONS[c], 1000 + i) for i in ids(s)], HS, L.prepare); e = 1000 * K.launch_rms(b, D, L.GEO, True, threads=1); E[f"{c}|{s}"] = e; k = old[f"{c}|{s}|keep"]; d = (k - e)[:, 1]; x = d[np.isfinite(d)]; m, lo, hi = boot(d); p = wilcoxon(x, alternative="less").pvalue; won += m < 0; met += p < .05 and hi < 0
            print(f"   {s}: rolling {np.nanmean(old[f'{c}|{s}|roll+mu'][:, 1]):.1f}, forgets {np.nanmean(old[f'{c}|{s}|forget'][:, 1]):.1f}, constant {np.nanmean(e[:, 1]):.1f}, ours {np.nanmean(k[:, 1]):.1f} mm; ours - constant {m:+.1f} [{lo:+.1f}, {hi:+.1f}], better in {(x < 0).sum()} of {len(x)}, p = {p:.1e}")
    print(f"ours better in {won} of 15 combinations, rule (p < 0.05 and interval below zero) met in {met}"); np.savez_compressed(OUT / "cams.npz", **E)
