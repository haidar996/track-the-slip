"""Does the filter need the MEMORY of the spin?  The spin after a bounce is multiplied by r: 1 = our filter, 0 = every bounce deletes the spin (restart of the sliding), free = r is learned, start 0.5.
Everything else (law, 16 numbers, learning, data) as in the locked programs.  Usage: run.py check | sim|real forget|free [START]"""
import sys, json, time
import numpy as np
S = "experiments/review_2026-12-25/spinmem"; sys.path.insert(0, S); import slipkf as K; assert "spinmem" in K.__file__
A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = ["experiments/real_ball", "experiments", "."]
if "free" in A: K.SPEC["c_t"] = (0, .5, -.3, 1.5, "all")
import step_10b_learn as L, step_11f_residual as R; import real_test as T, real_data as RD
GEO_SIM = K.geometry(1.22, (-0.041, 0.0, 0.143, 0.125)); L.GEO = GEO_SIM; ids = L.SPLIT["val"] + L.SPLIT["test"]; mm = lambda x: np.round(1000 * np.nanmean(x, 0), 1)
simC = lambda: K.make_data(R.records("C", "all_real", ids), L.HS3, L.prepare)
if A[0] == "check":
    q = min((json.load(open(f"outputs/step3/B_all_real/slip+mu_s{j}.json")) for j in range(3)), key=lambda r: r["train_error"])["numbers"]; D = simC(); print("r = 1 must be the original filter: C development", mm(K.launch_rms(q | {"c_t": 1.0}, D, L.GEO, True)), "(known 0.5 s: 52.4); r = 0 without new learning", mm(K.launch_rms(q | {"c_t": 0.0}, D, L.GEO, True)))
    q = json.loads(T.LOCKED.read_text())["slip+mu"]["numbers"]; D = RD.build(RD.load_hits(T.NEW), T.HS)[0]; e = K.launch_rms(q | {"c_t": 1.0}, D, RD.GEO, True); print("new real hits, r = 1:", mm(e), "largest difference to the result file (mm):", f"{np.nanmax(np.abs(1000 * e - np.load(T.NEW / 'result.npz')['E|slip+mu'])):.1e}")
elif A[0] == "sim":
    t = time.time(); D, D3, tr, va, te = L.load("B", "all_real", 350); v, on, r = L.learn(D, tr, va, "slip+mu", int(A[2]) if len(A) > 2 else 0, 200, 0.08, 1); th = K.to_params(v, on); e = 1000 * K.launch_rms(th, simC(), L.GEO, True); np.save(f"{S}/sim_{A[1]}.npy", e)
    print(f"SIM {A[1]}: learned on B, error {1000 * r['train_error']:.1f} mm; share of the spin that survives r = {th['c_t']:.2f}; C 0.2/0.5/1.0 s: {np.round(np.nanmean(e, 0), 1)}; at a limit {r['at_bound']} ({time.time() - t:.0f} s)")
else:
    t = time.time(); H = RD.load_hits(T.OLD); D = RD.build(H, (0.5,))[0]; tr = np.arange(len(H)); L.GEO = RD.GEO; L.BATCH = len(tr); best = None
    for j in range(3):
        v, on, r = L.learn(D, tr, tr, "slip+mu", j, 200, 0.08, 1); th = K.to_params(v, on); print(f"   REAL {A[1]} start {j}: learning error {1000 * r['train_error']:.2f} mm, r = {th['c_t']:.2f}, at a limit {r['at_bound']} ({time.time() - t:.0f} s)", flush=True)
        if best is None or r["train_error"] < best[0]: best = (r["train_error"], th)
    e = 1000 * K.launch_rms(best[1], RD.build(RD.load_hits(T.NEW), T.HS)[0], RD.GEO, True); np.save(f"{S}/real_{A[1]}.npy", e); json.dump({k: float(x) for k, x in best[1].items()}, open(f"{S}/real_{A[1]}.json", "w")); print(f"REAL {A[1]}: learned on the 90 old hits, r = {best[1]['c_t']:.2f}; 242 new hits 0.2/0.5/1.0 s: {np.round(np.nanmean(e, 0), 1)} mm")
