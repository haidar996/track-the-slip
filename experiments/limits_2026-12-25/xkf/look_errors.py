"""Where does the error of the sliding hits come from?  Forecast 0.5 s ahead, picture by picture; the wall is at x = +L, so 'normal' = x, 'along' = y (sign: along the motion).
Filters: 'none' learned on the 90 normal hits (numbers of the same fold), and the same numbers with a fixed start: rolls (s_m 0), half (0.5), no spin (1).
Groups by the time of the forecast: before the hit with the target before the hit | before the hit with the target after it | 0-0.1 s, 0.1-0.3 s, > 0.3 s after the hit."""
import sys, json, glob; sys.dont_write_bytecode = True
from pathlib import Path
sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn as LE, numpy as np
from real_data import target, L, GEO
K, R = LE.K, LE.R; H, normal = LE.data("both"); a = np.r_[np.zeros(normal.sum()), np.load(LE.SLIDE / "errors.npz")["a"]]; m = np.array([h["match"] for h in H]); FO = LE.folds([h for h, n in zip(H, normal) if n])[0]; H90 = [h for h, n in zip(H, normal) if n]; match = {H90[te[0]]["match"]: i for i, te in FO.items()}
best = lambda pat: min((json.loads(Path(p).read_text()) for p in glob.glob(str(pat))), key=lambda r: r["train_error"])["numbers"]
G = ["target before the hit", "hit in between", "0-0.1 s after", "0.1-0.3 s after", "> 0.3 s after"]
def group(t): return 0 if t + .5 <= 0 else 1 if t <= 0 else 2 if t < .1 else 3 if t < .3 else 4
def run(h, th, slip=True):
    f = K.SlipKF(th, slip, L=L, obs=None); out = []; t0 = h["t"][np.flatnonzero(h["use"])[0]]
    for k, t in enumerate(h["t"]):
        f.update(t, h["Z"][k] if h["use"][k] else None, bool(h["use"][k]))
        if k % 6 or not f.ready: continue
        X, ok = target(h, np.array([t + .5]));
        if ok[0]: p = f.forecast(.5); out.append([group(t), p[0] - X[0, 0], (p[1] - X[0, 1]) * np.sign(f._S[3]), t, *f._S[2:6]])
    return np.array(out).reshape(-1, 8)
if __name__ == "__main__":
    for name, s in (("24 hits that still slide", ~normal & (a <= -1)), ("90 normal hits", normal)):
        print(f"\n{name}: RMS error in mm (mean error normal to the wall, + = forecast too near to the wall / mean error along the wall, + = too far)\n{'':16s}" + "".join(f"{g:>34s}" for g in G))
        for v in ("none", "rolls", "half", "no spin", "roll"):
            Q = []
            for i in np.flatnonzero(s):
                th = best(R / f"outputs/real_ball/learned_v2/{'roll+mu' if v == 'roll' else 'slip+mu'}_fold{match.get(m[i], 'all')}_s?.json"); th = th | ({"rolls": dict(s_m=0.), "half": dict(s_m=.5), "no spin": dict(s_m=1.)}.get(v, {})); Q.append(run(H[i], th, v != "roll"))
            Q = np.concatenate(Q); print(f"{v:16s}" + "".join((lambda q: f"{1000 * np.sqrt((q[:, 1:3] ** 2).sum(1).mean()):14.0f} ({1000 * q[:, 1].mean():+5.0f}/{1000 * q[:, 2].mean():+5.0f}) n{len(q):4d}")(Q[Q[:, 0] == g]) if (Q[:, 0] == g).any() else f"{'-':>34s}" for g in range(5)))
