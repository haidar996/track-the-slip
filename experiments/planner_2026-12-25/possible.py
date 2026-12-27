"""In how many development launches of C is the ball slow enough and within reach at some time?  Uses only the true motion of the ball (no estimator, no planner).
possible.py [LIST.json VMEET R_IN R_OUT]    with the four values: write the list of these launches"""
import sys, json, glob
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; F = sorted(glob.glob(str(R / "outputs/truth_c_dev/launch_????.npz"))); X = []
for f in F: z = np.load(f); t = (np.arange(len(z["pos3"])) + 1) * .002; X.append((int(Path(f).stem[-4:]), t[::5], np.hypot(*z["pos3"][::5, :2].T), np.hypot(*z["vel3"][::5, :2].T)))
def window(x, vm, a, b, t0=1.0):
    """Longest time without a break (s) in which the ball moves with 0.1 m/s ... vm inside the reach, not before t0 (the arm needs time to get there)."""
    _, t, r, v = x; g = (t >= t0) & (v >= .1) & (v <= vm) & (r >= a) & (r <= b); best = run = 0
    for q in g: run = run + 1 if q else 0; best = max(best, run)
    return best * .01
print(len(X), "launches.  Number with a moving, slow ball within reach for at least 0.3 s (after 1.0 s):")
for vm in (.4, .6, .8, 1.0, 1.2): print(f"   up to {vm} m/s:", "  ".join(f"reach {a}-{b} m: {sum(window(x, vm, a, b) >= .3 for x in X):3d}" for a, b in ((.32, .68), (.28, .72), (.25, .75))))
old = [r for p in glob.glob(str(R / "outputs/step7/true_all_real.*json")) for r in json.loads(Path(p).read_text())["results"]]; mv = {r["id"] for r in old if r["lifted"] and r["ball_speed"] >= .1}; print(f"old planner with perfect knowledge: {len(mv)} of {len(old)} launches lifted out of the motion; median ball speed {np.median([r['ball_speed'] for r in old if r['id'] in mv]):.2f} m/s, 90 % below {np.quantile([r['ball_speed'] for r in old if r['id'] in mv], .9):.2f} m/s, median time {np.median([r['t_catch'] for r in old if r['id'] in mv]):.2f} s")
if len(sys.argv) > 1: L = [x[0] for x in X if window(x, *map(float, sys.argv[2:5])) >= .3]; np.random.default_rng(1).shuffle(L); Path(sys.argv[1]).write_text(json.dumps([int(i) for i in L])); print(len(L), "launches written;", len(set(L) & mv), "of them lifted by the old planner")
