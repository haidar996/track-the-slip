"""Independent check of 'belief frozen at the first bounce' in simulator C (MuJoCo contact, numbers learned on B): there the true spin is known.
If the explanation is right, freezing must help for balls that still slide at the first wall and cost little for balls that roll.  150 development launches; the rule 'slides' = slip speed at the floor just before the first bounce > 0.1 m/s."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn as LE, numpy as np, json, glob
K, S10, RS, R = LE.K, LE.S10, LE.RS, LE.R; IDS = S10.SPLIT["val"] + S10.SPLIT["test"]; r = 0.03
def slip_at_wall(i):
    z = np.load(R / f"outputs/raw_60hz_c_dev/launch_{i:04d}.npz"); b = z["bounces"]
    if len(b) == 0: return np.nan, np.nan, np.nan
    k = max(0, np.searchsorted(z["t_phys"], b[0][0]) - 6); v, w = z["vel"][k], z["spin"][k]; t0 = float(b[0][0]); return float(np.hypot(v[0] - r * w[1], v[1] + r * w[0])), float(np.hypot(*v)), t0
S = np.array([slip_at_wall(i) for i in IDS]); print(f"{len(IDS)} launches, {np.isfinite(S[:, 0]).sum()} with a bounce; first bounce after {np.nanmedian(S[:, 2]):.2f} s (median); slides at the first wall: {(S[:, 0] > .1).sum()}, median slip there {np.nanmedian(S[S[:, 0] > .1, 0]) if (S[:, 0] > .1).any() else 0:.2f} m/s")
boot = lambda d: np.percentile(d[np.random.default_rng(0).integers(0, len(d), (20000, len(d)))].mean(1), [2.5, 97.5])
for c in ("ideal", "all_real"):
    D = K.make_data(RS.records("C", c, IDS), LE.HS, S10.prepare)
    for x in ("bank", "hop+bank", "hop+bank+lam"):
        f = glob.glob(str(LE.OUT / f"sim_B_{c}" / f"{x}_s?.json"))
        if not f: continue
        th = min((json.loads(Path(p).read_text()) for p in f), key=lambda q: q["train_mm"])["numbers"]; e0 = 1000 * K.launch_rms(th, D, LE.SIM_GEO, True, threads=1)[:, 1]; e1 = 1000 * K.launch_rms({**th, "fz": 1.}, D, LE.SIM_GEO, True, threads=1)[:, 1]
        for t, g in (("slides at the first wall", S[:, 0] > .1), ("rolls at the first wall", S[:, 0] <= .1)):
            g = g & np.isfinite(e0) & np.isfinite(e1); d = (e1 - e0)[g]
            if g.sum() > 4: print(f"C {c:9s} {x:13s} {t:26s} n {g.sum():3d}   not frozen {e0[g].mean():6.1f} -> frozen {e1[g].mean():6.1f}   {d.mean():+5.2f} [{boot(d)[0]:+5.2f}, {boot(d)[1]:+5.2f}]   better in {(d < -.05).sum()}, worse in {(d > .05).sum()}", flush=True)
