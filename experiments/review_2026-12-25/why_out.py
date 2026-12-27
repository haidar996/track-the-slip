import numpy as np, glob, sys
f = sorted(glob.glob(sys.argv[1] + "/fits/2026-*.npz")); rows = []
for n, p in enumerate(f):
    z = np.load(p); M = z["M"]; c = {k: i for i, k in enumerate(z["keys"])}
    if len(M) == 0: continue
    for e in np.unique(M[:, c["event"]]):
        v = M[M[:, c["event"]] == e]; best = max(range(len(v)), key=lambda i: (v[i, c["useful"]], v[i, c["clean"]], np.nan_to_num(v[i, c["seen_before"]] + v[i, c["seen_after"]]))); rows.append(np.r_[n, v[best]])
D = np.array(rows); g = lambda k: D[:, 1 + c[k]]
rules = {"turns within 10 cm of the wall": np.abs(g("stop")) < 100, "not at a goal": g("goal") != 1, "seen before > 80 %": g("seen_before") > .8, "seen after > 80 %": g("seen_after") > .8, "no robot within 20 cm": g("robot") > 200, "not flying": g("height") < 40, "at least 0.6 m/s": g("vn") >= 600, "rolls freely before": (g("a_before") > -1000) & (g("a_before") < 400)}
A = np.array(list(rules.values())); print(len(D), "arrivals,", int(A.all(0).sum()), "useful (stored:", int((g("useful") == 1).sum()), ")")
for i, k in enumerate(rules): o = np.delete(A, i, 0).all(0); print(f"  only this rule removes: {int((o & ~A[i]).sum()):4d}   {k}")
o = np.delete(A, 7, 0).all(0); a = g("a_before")[o] / 1000; print("acceleration along the way before the hit, all other rules fulfilled (m/s2):", np.round(np.percentile(a, [2, 10, 25, 50, 75, 90, 98]), 2), " below -1.0:", int((a <= -1).sum()), " above +0.4:", int((a >= .4).sum()))
