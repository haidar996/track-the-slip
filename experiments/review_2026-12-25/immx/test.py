"""Is the IMM forecast of the project handicapped by mixing states before and after a bounce?  Development launches (validation + test part, 150 per set), learned on B.  Usage: test.py SET COND"""
import sys, json, math, ctypes
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "experiments"); s, cond = sys.argv[1:3]; sys.argv = sys.argv[:1]
import immkf as I, slipkf as K, step_10b_learn as L
import step_11f_residual as R
lib = ctypes.CDLL("experiments/review_2026-12-25/immx/mc.so"); p = I._p; ids = L.SPLIT["val"] + L.SPLIT["test"]; recs = R.records(s, cond, ids); D = K.make_data(recs, L.HS3, L.prepare); H = np.array(L.HS3); d = ctypes.c_double
best = lambda folder, f: min((json.load(open(f"outputs/{folder}/B_{cond}/{f}_s{j}.json")) for j in range(3)), key=lambda r: r["train_error"])["numbers"]
tab = {}
for f in ("imm", "imm+mu"):
    th = best("step3_opponents", f); kf = I.IMMKF(th); tab[f + " as in the project"] = 1000 * I.launch_rms(th, D, L.GEO, False); E = {k: np.zeros((len(ids), 3)) for k in ("mixed, steps of 2 ms", "exact (no mixing of states), 300 paths")}
    for l, r in enumerate(recs):
        kf.reset(); q = D["off"][l] // 6
        for k in range(6 * int(D["nb"][l]) - 5 if D["nb"][l] else 0):
            kf.update(float(r["t_capture"][k]), r["xy"][k], bool(r["valid"][k]))
            if k % 6 or not D["ok"][q + k // 6].any(): continue
            o, g, tau = D["ok"][q + k // 6] > 0, D["tg"][q + k // 6], float(D["tau"][q + k // 6]); out = np.zeros((3, 2)); a = (p(H), p(kf.th), p(kf.ths), p(kf.geo))
            lib.merged(p(kf.F), d(tau), 3, *a, d(0.002), p(out)); E["mixed, steps of 2 ms"][l] += o * ((out - g) ** 2).sum(1)
            lib.mc(p(kf.F), d(tau), 3, a[0], 300, 1000 * l + k, a[1], a[2], a[3], d(0.005), p(out)); E["exact (no mixing of states), 300 paths"][l] += o * ((out - g) ** 2).sum(1)
    for k, e in E.items(): tab[f"{f} {k}"] = np.where(D["count"] > 0, 1000 * np.sqrt(e / np.maximum(D["count"], 1)), np.nan)
for f in ("roll+mu", "slip+mu"): tab[f] = 1000 * K.launch_rms(best("step3", f), D, L.GEO, f.startswith("slip"))
print(f"--- {s}, {cond}: {int(np.isfinite(tab['roll+mu'][:, 1]).sum())} launches, error 0.2 / 0.5 / 1.0 s (mm)"); [print(f"   {k:52s}", "  ".join(f"{x:6.1f}" for x in np.nanmean(v, 0))) for k, v in tab.items()]
