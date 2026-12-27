"""When is the extended filter better?  Error 0.5 s ahead by the time of the forecast (s after the wall).  All filters learned on the same 113 hits, every match without itself; mean over the hits that have such forecasts.
If the model of the hop and of the camera view is right, the gain must be largest just after the wall, and larger for fast balls."""
import sys, json, glob; sys.dont_write_bytecode = True
from pathlib import Path
sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn as LE, numpy as np
from real_data import build, GEO
from real_learn import interval
K = LE.K; H, normal = LE.data("both"); m = np.array([h["match"] for h in H]); v = np.array([abs(h["speed"]) for h in H]); HF, _ = LE.data("free"); FO, mf = LE.folds(HF); CAM = LE.cams(H); V = ("roll", "roll+hop", "none", "hop", "hop+bank"); P = ((-9, -.5), (-.5, 0), (0, .1), (.1, .2), (.2, .5)); E = {}
best = lambda x, i: min((json.loads(Path(p).read_text()) for p in glob.glob(str(LE.OUT / "real_free" / f"{x}_fold{i}_s?.json"))), key=lambda r: r["train_mm"])["numbers"]
for ph in P:
    D = build(H, (.5,), phase=ph)[0]; D["cam"] = CAM
    for x in V:
        e = np.full(len(H), np.nan)
        for i, te in FO.items(): q = np.flatnonzero((m == HF[te[0]]["match"]) & normal); e[q] = 1000 * K.launch_rms(best(x, i), D, GEO, not x.startswith("roll"), ids=q)[:, 0] if len(q) else np.nan
        E[ph, x] = e
for t, s in (("90 normal hits", normal), ("faster than 1.5 m/s", normal & (v >= 1.5)), ("slower than 1.5 m/s", normal & (v < 1.5))):
    print(f"\n{t}\n{'forecast made (s after the wall)':34s}" + "".join(f"{x:>10s}" for x in V) + "    hop+bank against none [95 %]")
    for ph in P:
        d = E[ph, "hop+bank"][s] - E[ph, "none"][s]; q = np.isfinite(d)
        if q.sum() < 5: continue
        lo, hi = interval(d[q], m[s][q]); print(f"{(f'{ph[0]} to {ph[1]}' if ph[0] > -9 else 'more than 0.5 before'):24s} n {q.sum():3d}    " + "".join(f"{np.nanmean(E[ph, x][s]):10.1f}" for x in V) + f"    {d[q].mean():+6.1f} [{lo:+6.1f}, {hi:+6.1f}]")
