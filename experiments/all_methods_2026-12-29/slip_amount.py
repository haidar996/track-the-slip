"""The slip that each filter assumes right after a bounce, the slip that the balls really had, and the error of the filters (Figure "amount" and section "What counts is the amount of slip").
Reads stored results only: no filter runs, nothing is learned.  Slip = speed of the lowest point of the ball away from the wall, right after the bounce, as a multiple of the new speed of the ball away from the wall.
  rolling 0; forgets 1 (spin zero); constant: learned rho_n; our law: head-on hit of a rolling ball at the median speed towards the wall, 1 + (1 - 5/2 k) / e with k = min(2/7, mu_w (1 + e)), e = e0 - beta v
  real balls: 7/2 (1 - speed when it rolls again / speed when it leaves the wall), from the motion law that the reading program fitted to the images (no filter; solid ball); simulator C: true velocity and spin after every bounce
Run from ball_estimation/:  python3 -W ignore -B experiments/all_methods_2026-12-29/slip_amount.py   ->  outputs/all_methods/slip_amount.json"""
import glob, json, sys; sys.dont_write_bytecode = True; sys.argv = sys.argv[:1]
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "paper")]
from make_figures import boot, boot_matches, hits
read = lambda p: json.loads((R / p).read_text()); best = lambda pat, key: min((read(pat.format(j)) for j in range(3)), key=lambda r: r[key])["numbers"]; quart = lambda x: [float(v) for v in np.percentile(x, (25, 50, 75))]


def law(t, v): e = float(np.clip(t["e_wall"] - t.get("beta", 0) * v, .05, .99)); return 1 + (1 - 2.5 * min(2 / 7, t["mu_w"] * (1 + e))) / e


def truth():
    """Simulator C, the 500 launches of the last test: slip right after every bounce and speed towards the wall before it (bounces with at least 0.1 m/s before and after)."""
    out = []
    for f in sorted(glob.glob(str(R / "outputs/constant_slip_test/test/truth/launch_*.npz"))):
        z = np.load(f); t, v, w = z["t_phys"], z["vel3"].astype(float), z["spin"].astype(float) * 0.030; U = np.c_[v[:, 0] - w[:, 1], v[:, 1] + w[:, 0]]
        for when, axis, sign, _ in np.atleast_2d(z["bounces"]):
            axis = int(axis); a = np.searchsorted(t, when); away = -sign * v[a:a + 15, axis]
            if not len(away): continue
            k = a + int(np.argmax(away)); new, old = -sign * v[k, axis], sign * v[max(a - 8, 0), axis]                 # the contact lasts some milliseconds: the fastest moment within 30 ms is its end
            if min(new, old) >= 0.1: out.append((-sign * U[k, axis] / new, old))
    return np.array(out)


C, sim = truth(), min((read(f"outputs/step3/B_all_real/slip+mu_s{j}.json") for j in range(3)), key=lambda r: r["train_error"])["numbers"]; err = np.load(R / "outputs/constant_slip_test/test/errors.npz"); OUT = {}
pic = lambda H: 3.5 * (1 - np.array([h["roll"] / h["out"] for _, h in H])); speed = lambda H: float(np.median([abs(h["vn"]) for _, h in H])) / 1000; J5 = read("outputs/real_ball_2025/result.json"); H = {"2026": hits(), "2025": hits("outputs/real_ball_2025", J5["test_matches"])}
own = {"2026": read("experiments/real_ball/locked_numbers.json")["slip+mu"]["numbers"], "2025": best("outputs/real_ball_2025/learned/none_s{}.json", "train_mm")}; X = np.load(R / "outputs/all_methods/real.npz", allow_pickle=True)
e = {m: err[f"all_real|{m}"][:, 1] for m in ("rolling", "forgets", "constant", "ours")}; v = float(np.median(C[:, 1])); a = dict(rolling=0.0, forgets=1.0, constant=best("outputs/review_constant_slip/constant_sim_s{}.json", "train_mm")["rho_n"], ours=law(sim, v))
OUT["C"] = dict(balls=quart(C[:, 0]), bounces=len(C), speed=v, filters={m: dict(slip=a[m], mean=float(np.nanmean(e[m])), difference=[float(x) for x in boot(e[m] - e["ours"])]) for m in e})
for y in ("2026", "2025"):
    e = {m: X[f"{y}|{m}"][:, 1] for m in ("rolling", "forgets", "constant", "ours")}; v = speed(H[y]); a = dict(rolling=0.0, forgets=1.0, constant=best(f"outputs/review_constant_slip/constant_{y}_s{{}}.json", "train_mm")["rho_n"], ours=law(own[y], v))
    OUT[y] = dict(balls=quart(pic(H[y])), bounces=len(H[y]), speed=v, law_with_constants_of_B=law(sim, v), filters={m: dict(slip=a[m], mean=float(np.nanmean(e[m])), difference=[float(x) for x in boot_matches(e[m] - e["ours"], X[f"{y}|match"])] if m != "ours" else [0.0] * 3) for m in e})
(R / "outputs/all_methods/slip_amount.json").write_text(json.dumps(OUT, indent=1))
for k, o in OUT.items(): print(k, f"{o['bounces']} bounces, median speed {o['speed']:.2f} m/s; slip of the balls {o['balls'][1]:.2f} [{o['balls'][0]:.2f}, {o['balls'][2]:.2f}]" + (f"; law with the constants of B {o['law_with_constants_of_B']:.2f}" if k != "C" else "")); [print(f"   {m:9s} slip {f['slip']:.2f}  error {f['mean']:.1f} mm, minus ours {f['difference'][0]:+.1f} [{f['difference'][1]:+.1f}, {f['difference'][2]:+.1f}]") for m, f in o["filters"].items()]
