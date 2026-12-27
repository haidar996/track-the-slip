"""Why does the online filter differ a little (at most 0.06 mm) from the fast program?  Claim: only because the online filter divides time steps longer than 20 ms.
Test: the same hits, but every long step is divided in the data, too (one more picture without a measurement).  Then both programs must agree to rounding.  Run: python3 -W ignore -B check_steps.py"""
import json
import numpy as np
from real_data import load_hits, build, GEO, ROOT, L
import slipkf as K
H = load_hits(); r = min((json.load(open(ROOT / f"outputs/step3/B_all_real/slip+mu_s{j}.json")) for j in range(3)), key=lambda r: r["train_error"])["numbers"]


def online(h, D, i):
    kf = K.SlipKF(r, True, L=L, obs=None); e = []; o = D["ok"].reshape(-1)[D["off"][i] // 6:][:D["nb"][i]]; g = D["tg"].reshape(-1, 2)[D["off"][i] // 6:][:D["nb"][i]]
    for k in range(min(6 * D["nb"][i], len(h["t"]))):
        kf.update(h["t"][k], h["Z"][k] if h["use"][k] else None, bool(h["use"][k]))
        if k % 6 == 0 and o[k // 6]: e.append(((np.array(kf.forecast(.5)[:2]) - g[k // 6]) ** 2).sum())
    return np.sqrt(np.mean(e)) if e else np.nan


def divide(h):
    long = np.flatnonzero(np.diff(h["t"]) > 0.02) + 1; t = np.insert(h["t"], long, (h["t"][long] + h["t"][long - 1]) / 2); return dict(h, t=t, Z=np.insert(h["Z"], long, 0.0, 0), use=np.insert(h["use"], long, False)), len(long)


for name, X in (("as saved", H), ("long steps divided", [divide(h)[0] for h in H])):
    D = build(X, (0.5,))[0]; f = K.launch_rms(r, D, GEO, True)[:, 0]; d = 1000 * np.abs(f - np.array([online(h, D, i) for i, h in enumerate(X)])); print(f"{name:20s} largest difference {np.nanmax(d):.1e} mm, hits with more than 1e-9 mm: {(d > 1e-9).sum()} of {len(X)}")
print("long steps:", sum(divide(h)[1] for h in H), "of", sum(len(h["t"]) - 1 for h in H))
