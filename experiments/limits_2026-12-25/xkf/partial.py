"""Early look while the learning still runs: only the matches for which all 3 starts of VARIANT (learned on 90 + 30) are finished.   partial.py VARIANT"""
import sys, json, glob; sys.dont_write_bytecode = True
from pathlib import Path
V = sys.argv[1]; sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn as LE, numpy as np
from real_data import build, GEO
H, normal = LE.data("both"); FO, m = LE.folds(H); a = np.r_[np.zeros(normal.sum()), np.load(LE.SLIDE / "errors.npz")["a"]]; D3 = build(H, LE.HS)[0]; FO90 = LE.folds([h for h, n in zip(H, normal) if n])[0]; match = {H[te[0]]["match"]: i for i, te in FO90.items()}
best = lambda pat, key="train_mm": min((json.loads(Path(p).read_text()) for p in glob.glob(str(pat))), key=lambda r: r[key]); done = [i for i in FO if len(glob.glob(str(LE.OUT / "real_both" / f"{V}_fold{i}_s?.json"))) == 3]; X = {}
for name in ("roll 90", "none 90", "roll 90+30", "none 90+30", V + " 90+30"):
    v, data = name.split(" "); e = np.full(len(H), np.nan)
    for i in done:
        te = FO[i]; f = "roll+mu" if v == "roll" else "slip+mu"; r = best(LE.R / f"outputs/real_ball/learned_v2/{f}_fold{match.get(H[te[0]]['match'], 'all')}_s?.json", "train_error") if data == "90" else best(LE.OUT / "real_both" / f"{v}_fold{i}_s?.json"); e[te] = 1000 * LE.K.launch_rms(r["numbers"], D3, GEO, v != "roll", ids=te, threads=1)[:, 1]
    X[name] = e
C = np.load(LE.OUT / "clean.npz"); free = C["free"]; both = free & ~(C["kink_after"] > 15); s = np.isin(np.arange(len(H)), np.concatenate([FO[i] for i in done])); print("matches complete:", len(done)); P = {"normal": normal, "normal, free": normal & both, "slide": a <= -1, "slide, free before": (a <= -1) & free, "slide, free before+after": (a <= -1) & both, "get faster": a >= .4}; print(f"{'mean (median), mm':20s}" + "".join(f"{k + ' (' + str((s & q).sum()) + ')':>30s}" for k, q in P.items()))
for n, e in X.items(): print(f"{n:20s}" + "".join(f"{np.nanmean(e[s & q]):20.1f} ({np.nanmedian(e[s & q]):6.1f})  " if (s & q).any() else f"{'-':>30s}" for q in P.values()))
r = [best(LE.OUT / "real_both" / f"{V}_fold{i}_s?.json")["numbers"] for i in done]; print({k: [round(q[k], 2) for q in r] for k in ("cn", "b0", "b1", "s0", "mu_s", "mu_w", "e_wall", "sigma") if k in r[0]})
