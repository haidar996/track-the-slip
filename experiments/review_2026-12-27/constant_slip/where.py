"""Where does the memory of the spin beat a learned constant slip?  Explanation to test: only at bounces that the ball reaches while it still SLIDES; for a ball that rolls to the wall our own law is nearly a constant, too.
Simulator C (true spin is recorded), 147 development launches, realistic camera, learned on B, 0.5 s ahead, every scored forecast.  A forecast belongs to a bounce if the bounce lies between now and the target or was the last one before now.
Classes, fixed before the run: no bounce | the ball rolled at every one of these bounces (true slip just before the wall below 10 % of its speed) | it slid at one of them or more.  Intervals over launches.
Added after the first result (ours - constant: -0.9, -3.6 and -21.1 mm in the three classes): the last class is split.  Is the slip at the wall left over from the throw (first bounce of the launch) or from an earlier bounce?
A filter cannot see the size of the slip of a throw, but our filter computes the slip that a bounce leaves.  Usage: where.py"""
import sys, json; sys.dont_write_bytecode = True
from pathlib import Path
R0 = Path(__file__).resolve().parents[3]; S = Path(__file__).resolve().parent; sys.argv = sys.argv[:1]; sys.path.insert(0, str(S)); import slipkf as K; assert "constant_slip" in K.__file__
sys.path[:0] = [str(R0 / "experiments"), str(R0)]; import numpy as np, step_11f_residual as R
L = R.L; assert R.K is K and L.K is K; ids = L.SPLIT["val"] + L.SPLIT["test"]; rec = R.records("C", "all_real", ids); raw = [np.load(R0 / f"outputs/{L.SETS['C']}/launch_{i:04d}.npz") for i in ids]; D = K.make_data(rec, L.HS3, L.prepare)
l = np.concatenate([np.full(n, i) for i, n in enumerate(D["nb"])]); k = np.concatenate([6 * np.arange(n) for n in D["nb"]]); t = rec[0]["t_capture"][k]; tg = t + D["tau"] + 0.5; ok = D["ok"][:, 1] > 0
ours = min((json.load(open(R0 / f"outputs/step3/B_all_real/slip+mu_s{j}.json")) for j in range(3)), key=lambda r: r["train_error"])["numbers"]; con = min((json.loads((R0 / f"outputs/review_constant_slip/constant_sim_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_mm"])["numbers"]; E = {}
for m, (n, th) in enumerate((("ours", ours), ("constant", con))): K._core.slipkf_mode(m); E[n] = 1000 * np.hypot(*(R.trace(th, True, rec, D)[1][:, 1] - D["tg"][:, 1]).T)
c = np.zeros(len(l), int); c2 = c.copy(); share, rolls = [], 0
for i, r in enumerate(raw):
    b = r["bounces"].reshape(-1, 4)[:, 0]; T, V, w = r["t_phys"], r["vel"], 0.03 * r["spin"]; j = np.clip(np.searchsorted(T, b) - 3, 0, len(T) - 1); u = np.hypot(V[j, 0] - w[j, 1], V[j, 1] + w[j, 0]) / np.maximum(np.hypot(*V[j].T), 1e-6); share += list(u)
    for q in np.flatnonzero(l == i): a = np.flatnonzero((b > t[q]) & (b <= tg[q])); z = np.flatnonzero(b <= t[q]); x = u[np.r_[a, z[-1:]].astype(int)]; c[q] = 0 if not len(x) else 1 + (x > 0.1).any(); I = np.r_[a, z[-1:]].astype(int); c2[q] = 0 if not (x > 0.1).any() else 1 + (I[x > 0.1] > 0).any()
print(f"{len(share)} bounces of the 147 launches; the ball still slides at {100 * np.mean(np.array(share) > .1):.0f} % of them.  Check: mean of the errors per launch (RMS) ours {np.nanmean([np.sqrt(np.mean(E['ours'][ok & (l == i)] ** 2)) if (ok & (l == i)).any() else np.nan for i in range(len(ids))]):.1f}, constant {np.nanmean([np.sqrt(np.mean(E['constant'][ok & (l == i)] ** 2)) if (ok & (l == i)).any() else np.nan for i in range(len(ids))]):.1f} mm")
g = np.random.default_rng(1); G = g.integers(0, len(ids), (5000, len(ids)))
for x, n in enumerate(("no bounce", "the ball rolled at the wall", "the ball slid at the wall")):
    m = ok & (c == x); d = E["ours"] - E["constant"]; A = np.bincount(l[m], d[m], len(ids)); N = np.bincount(l[m], minlength=len(ids)); b = A[G].sum(1) / N[G].sum(1); lo, hi = np.percentile(b, [2.5, 97.5]); print(f"   {n:28s} {m.sum():5d} forecasts ({100 * m.sum() / ok.sum():.0f} %), {(N > 0).sum()} launches: ours {E['ours'][m].mean():5.1f}, constant {E['constant'][m].mean():5.1f} mm, difference {d[m].mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
for x, n in ((1, "slid at the first bounce only"), (2, "slid at a later bounce")):
    m = ok & (c2 == x); d = E["ours"] - E["constant"]; A = np.bincount(l[m], d[m], len(ids)); N = np.bincount(l[m], minlength=len(ids)); b = A[G].sum(1) / np.maximum(N[G].sum(1), 1); lo, hi = np.percentile(b, [2.5, 97.5]); print(f"   {n:30s} {m.sum():5d} forecasts ({100 * m.sum() / ok.sum():.0f} %), {(N > 0).sum()} launches: ours {E['ours'][m].mean():5.1f}, constant {E['constant'][m].mean():5.1f} mm, difference {d[m].mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
