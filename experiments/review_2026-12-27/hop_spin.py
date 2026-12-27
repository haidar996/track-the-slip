"""Is there independent evidence for the spin of the real balls?  An analysis after the tests (review of the whole work, 2026-12-27).  No filter takes part.

Idea.  The friction at the wall pushes a rolling ball UP (impulse J per mass), and the same push takes away spin: spin that is left / v = 1 - 5/2 J/v  (v: speed towards the wall).  So for every hit
      hop speed / v = 2/5 (1 - spin that is left / v).                                                                                                                                       (*)
The two sides are seen in different ways.  The hop: only through the perspective of the camera (a ball above the floor appears shifted away from the foot point of the camera) and the time without braking.
The spin that is left: only through the speeds along the floor, because rolling speed at the end = 5/7 (speed after the wall) - 2/7 (spin that is left).
Our filter has no height.  But the friction number of the wall that it learned from the positions predicts a hop: J/v = min(2/7, mu_w (1 + e) cos(angle)).

Rules, written before the program was run (a first look at the saved numbers of the motion law had shown: rank correlation of the two sides of (*) about 0.7 on 2025 and 0 on 2026; everything below is new):
  1. All useful test hits of both events with v >= 1 m/s (slower balls hop less than about 5 mm).  Saved numbers of the motion law "slides, then rolls, with hops" (fits/*.npz, locked reading, one camera per hit).
  2. Can the fit itself produce the correlation?  Synthetic hits: every fitted hit gets the hop share of another random hit, noise as large as the error of the fit on unseen pictures, and is fitted again with the same program.
     The correlation must then be near zero, and the hop that was put in must come out.
  3. A second measurement of the hop that does not use the motion away from the wall: hits within 20 degrees of head-on whose path is at least 1 m beside the camera.  Only the positions ALONG the wall, first 0.3 s:
     place, speed, constant braking (free) and the shift of the perspective by the hop (speed, share left after a landing).  Compared with the right side of (*), which comes from the motion AWAY from the wall.
  4. Correlations: Spearman, 95 % intervals by drawing whole matches (4000 draws).  Also the correlation inside the matches (match medians taken off).  Everything is reported.
Usage: hop_spin.py synthetic YEAR | table"""
import sys, json, ast, glob, os; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/real_ball"), "/home/haidar/.local/lib/python3.10/site-packages"]
import numpy as np
from scipy.stats import spearmanr
from all_hits import fit, law, AFTER
from read_matches import walls_of
Y5 = R / "outputs/real_ball_2025"; J = json.loads((Y5 / "result.json").read_text()); OUT = R / "outputs/review_hop_spin"


def hits(year):
    """One dict per useful test hit: saved numbers, times and places after the wall (as in the locked fit), camera."""
    F = Y5 if year == 2025 else R / "outputs/real_ball_test"; H = []
    for f in sorted(glob.glob(str(F / "fits/20*.npz"))):
        n = os.path.basename(f)[:-4]
        if year == 2025 and n not in J["test_matches"]: continue
        z, info = np.load(f), json.loads(str(np.load(F / f"{n}.npz")["info"])); M, c, P = z["M"], {k: i for i, k in enumerate(z["keys"])}, z["path"]; W, CAM, rb = walls_of(info), ast.literal_eval(info["camera_xyz_and_pixels"]), info["ball_radius"] or 21.5
        if not len(M): continue
        U = M[M[:, c["useful"]] == 1]
        for e in np.unique(U[:, c["event"]]):
            v = U[U[:, c["event"]] == e]; seen = np.round(v[:, c["seen_before"]] + v[:, c["seen_after"]], 3); m = v[np.lexsort((v[:, c["cam"]], -seen))[0]]; p = P[(P[:, 1] == e) & (P[:, 2] == m[c["cam"]])][:, 3:]
            ax, sg, _, wall = W[int(m[c["wall"]])]; C = CAM[int(m[c["cam"]])]; cam = np.array([wall - rb - sg * C[ax], C[1 - ax], C[2] - rb], float); j = np.flatnonzero((p[:, 0] > -0.045) & (p[:, 0] < 0.1)); k = j[np.argmin(p[j, 1])]; tc = -p[k, 0]
            q = p[k + 1:]; q = q[q[:, 0] <= AFTER + 1e-3 - tc]; H.append(dict(match=n, T=q[:, 0], Q=q[:, 1:], cam=cam, a_roll=1000 * -info.get("acc_roll", -0.32) or 320.0, **{k: m[i] for k, i in c.items() if k not in ("match", "cam")}))
    return H


def right(out, roll): return 0.4 * (1 - 3.5 * (5 / 7 * out - roll))                                # the right side of (*)


def along(h):
    """Hop speed (mm/s) from the positions along the wall only."""
    s = h["T"] <= 0.3; t, y, c, cz = h["T"][s], h["Q"][s, 1], h["cam"][1], h["cam"][2]; A = np.c_[np.ones_like(t), t, t * t]; best = (np.inf, np.nan)
    for ef in (0.2, 0.4, 0.6):
        for vz in np.arange(0, 1501, 20.0):
            z, a, g = np.zeros_like(t), 0.0, vz
            while g > 20: T = 2 * g / 9810; q = (t >= a) & (t < a + T); z[q] = g * (t[q] - a) - 4905 * (t[q] - a) ** 2; a += T; g *= ef
            g = z / (cz - z); b = (y + c * g) / (1 + g); r = b - A @ np.linalg.lstsq(A, b, rcond=None)[0]; e = (r ** 2).sum(); best = min(best, (e, vz))
    return best[1]


def rho(x, y, m, draws=4000):
    """Spearman and its interval (whole matches), and the correlation inside the matches."""
    g = np.random.default_rng(5); u = np.unique(m); I = [np.flatnonzero(m == a) for a in u]; b = [spearmanr(x[i], y[i])[0] for i in (np.concatenate([I[k] for k in g.integers(0, len(u), len(u))]) for _ in range(draws))]
    X, Y = x.copy(), y.copy()
    for i in I: X[i] -= np.median(x[i]); Y[i] -= np.median(y[i])
    k = np.concatenate([i for i in I if len(i) >= 4]); return f"{spearmanr(x, y)[0]:+.2f} [{np.nanpercentile(b, 2.5):+.2f}, {np.nanpercentile(b, 97.5):+.2f}]; inside the matches {spearmanr(X[k], Y[k])[0]:+.2f} ({len(k)} hits)"


def synthetic(year):
    H = [h for h in hits(year) if h["vn"] >= 1000]; g = np.random.default_rng(11); s = g.permutation([h["hop"] for h in H]); out = []
    for i, h in enumerate(H):
        q = fit(2, h["T"], h["Q"], h["vn"], h["cam"], h["a_roll"])[1]; w = q.copy(); w[7] = s[i] * h["vn"]; P = law(w[None], h["T"], h["cam"], h["a_roll"])[0] + g.normal(0, h["e2"], (len(h["T"]), 2)); f = fit(2, h["T"], P, h["vn"], h["cam"], h["a_roll"])[1]
        out.append([q[7] / h["vn"], q[2] / h["vn"], (q[2] - q[4] * q[6]) / h["vn"], s[i], f[7] / h["vn"], f[2] / h["vn"], (f[2] - f[4] * f[6]) / h["vn"], h["hop"], h["out"], h["roll"]])
    OUT.mkdir(exist_ok=True); np.save(OUT / f"synthetic_{year}.npy", np.array(out)); print(year, len(out), "hits done")


def table():
    learned = {2026: json.loads((R / "experiments/real_ball/locked_numbers.json").read_text())["slip+mu"]["numbers"], 2025: min((json.loads((Y5 / f"learned/none_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_mm"])["numbers"]}
    q3 = lambda x: "%.3f [%.3f, %.3f]" % tuple(np.percentile(x, [50, 25, 75])); store = {}
    for y in (2025, 2026):
        H = [h for h in hits(y) if h["vn"] >= 1000]; A = lambda k: np.array([h[k] for h in H]); m, v, hop, r = A("match"), A("vn") / 1000, A("hop"), right(A("out"), A("roll")); n = learned[y]; c = 1 / np.hypot(1, A("vl") / A("vn")); e = n["e_wall"] - n.get("beta", 0) * v
        J = np.minimum(2 / 7, n["mu_w"] * (1 + e) * c); print(f"\nRoboCup {y}: {len(H)} test hits with 1 m/s or more, {len(set(m))} matches.  Medians [middle half]\n   hop speed / v, measured {q3(hop)};  right side of (*), from the speeds {q3(r)};  predicted by the friction number that our filter learned (mu_w = {n['mu_w']:.2f}) {q3(J)}")
        print(f"   rank correlation of the two sides of (*): {rho(hop, r, m)}"); u = [x for x in np.unique(m) if (m == x).sum() >= 4]; a, b = (np.array([np.median(z[m == x]) for x in u]) for z in (hop, r)); print(f"   medians of the {len(u)} matches with 4 hits or more: {spearmanr(a, b)[0]:+.2f}")
        f = OUT / f"synthetic_{y}.npy"
        if f.exists():
            S = np.load(f); print(f"   the fit repeated here against the saved one, largest difference of the hop share {np.abs(S[:, 0] - S[:, 7]).max():.3f} (median {np.median(np.abs(S[:, 0] - S[:, 7])):.4f})\n   SYNTHETIC hits with exchanged hops: hop put in against hop found {spearmanr(S[:, 3], S[:, 4])[0]:+.2f}, median error {np.median(np.abs(S[:, 3] - S[:, 4])):.3f};  two sides of (*): {rho(S[:, 4], right(S[:, 5], S[:, 6]), m)}")
        s = [i for i, h in enumerate(H) if abs(h["vl"]) < np.tan(np.radians(20)) * h["vn"] and abs(np.median(h["Q"][h["T"] <= .3, 1]) - h["cam"][1]) >= 1000]; w = np.array([along(H[i]) / H[i]["vn"] for i in s])
        print(f"   second measurement (only the motion along the wall), {len(s)} hits: hop / v {q3(w)};  against the first measurement {spearmanr(w, hop[s])[0]:+.2f};  against the right side of (*): {rho(w, r[s], m[s])}"); store |= {f"{y}|hop": hop, f"{y}|right": r, f"{y}|filter": J, f"{y}|match": m, f"{y}|second": w, f"{y}|which": np.array(s), f"{y}|v": v}
    OUT.mkdir(exist_ok=True); np.savez_compressed(OUT / "result.npz", **store)


if sys.argv[1] == "synthetic": synthetic(int(sys.argv[2]))
else: table()
