"""Our numbers for the real floor against the calibration of the league that is stored in the same logs (review 8, 2026-12-30).  Nothing is learned, no filter runs.

The geometry message of the SSL vision software contains a two-phase model for KICKED balls: sliding deceleration, rolling deceleration, and the share of the first speed at which the ball rolls (k_switch, 5/7 = 0.714 for
a solid ball without spin).  Compared with:
  1. the constants that our slip filter learned from wall hits (deceleration while sliding mu_s g, while rolling at 1 m/s a_0 (1 + kappa)),
  2. the motion law that was fitted to every single hit without a filter: deceleration while the ball slides away from the wall = (out - roll) v / duration of the slide,
  3. the factor of the floor that follows from hop and speeds (floor_factor.py), per size of the field, because the calibration of 2025 differs between the fields.
Rule for 2 (written before the run): all useful test hits whose slide lasts at least 0.05 s, median per event and field with a 95 % interval from drawing whole matches.  Also only hits with small hops (hop speed below 0.15 of
the speed towards the wall), because a hopping ball is not braked in the air: if the low learned value of 2026 comes from the hops, these hits must brake harder."""
import sys, json; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[2]; S = R / "experiments/review_2026-12-27/hop_spin.py"
ns = {"__file__": str(S), "__name__": "hop_spin_functions"}; exec(compile(S.read_text().split("\nif sys.argv[1]")[0], str(S), "exec"), ns); np = ns["np"]; g = np.random.default_rng(8)


def ci(x, m, draws=4000):
    if len(x) < 4: return f"({len(x)} hits)"
    u = np.unique(m); I = [np.flatnonzero(m == a) for a in u]; b = [np.median(x[np.concatenate([I[k] for k in g.integers(0, len(u), len(u))])]) for _ in range(draws)]; return "%.2f [%.2f, %.2f] (%d hits, %d matches)" % (np.median(x), *np.percentile(b, [2.5, 97.5]), len(x), len(u))


learned = {2026: json.loads((R / "experiments/real_ball/locked_numbers.json").read_text())["slip+mu"]["numbers"], 2025: min((json.loads((R / f"outputs/real_ball_2025/learned/none_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_mm"])["numbers"]}
for y in (2026, 2025):
    F = R / ("outputs/real_ball_2025" if y == 2025 else "outputs/real_ball_test"); H = ns["hits"](y); info = {n: json.loads(str(np.load(F / f"{n}.npz")["info"])) for n in {h["match"] for h in H}}; n = learned[y]
    print(f"\nRoboCup {y}\n   our slip filter learned: sliding {9.81 * n['mu_s']:.2f} m/s2, rolling at 1 m/s {n['a0'] * (1 + n['k']):.2f} m/s2" if "a0" in n else f"\nRoboCup {y}: learned numbers {n}")
    A = lambda k: np.array([h[k] for h in H], float); m = np.array([h["match"] for h in H]); L = np.array([info[x]["length"] for x in m]); out, roll, hop, v, sl = A("out"), A("roll"), A("hop"), A("vn") / 1000, A("slide"); a = (out - roll) * v / sl; f = (roll + 1 - 2.5 * hop) / (out + 1 - 2.5 * hop)
    for size in (9000, 12000):
        s = L == size; cal = {tuple(round(-info[x][k], 3) if k != "k_switch" else round(info[x][k], 3) for k in ("acc_slide", "acc_roll", "k_switch")) for x in set(m[s])}; ok = s & (sl >= 0.05) & np.isfinite(a)
        print(f"   field of {size // 1000} m: league: sliding / rolling / k_switch {sorted(cal)}\n      deceleration in the slide, single hits: {ci(a[ok], m[ok])};   with small hops only: {ci(a[ok & (hop < .15)], m[ok & (hop < .15)])};   v >= 1 m/s: {ci(a[ok & (v >= 1)], m[ok & (v >= 1)])}\n      duration of the slide {np.median(sl[ok]):.2f} s;   factor of the floor (v >= 1 m/s) {ci(f[s & (v >= 1)], m[s & (v >= 1)])}")

print("\nWithout any motion law: speed away from the wall (share of the speed before it) in windows after the hit, straight line through the positions of each window, median over the hits with v >= 1 m/s whose whole first 0.35 s are seen.")
print("Largest braking between neighbouring windows = lower limit of the deceleration in the slide.  With the calibration for kicked balls the whole loss would be over after the time in the last column.")
for y in (2026, 2025):
    F = R / ("outputs/real_ball_2025" if y == 2025 else "outputs/real_ball_test"); H = [h for h in ns["hits"](y) if h["vn"] >= 1000]; info = {n: json.loads(str(np.load(F / f"{n}.npz")["info"])) for n in {h["match"] for h in H}}
    for size in (9000, 12000):
        E = np.arange(0.015, 0.36, 0.055); S = []; V = []
        for h in H:
            if info[h["match"]]["length"] != size: continue
            r = []
            for a, b in zip(E[:-1], E[1:]):
                s = (h["T"] >= a) & (h["T"] < b); r.append(abs(np.polyfit(h["T"][s], h["Q"][s, 0], 1)[0]) / h["vn"] if s.sum() >= 3 else np.nan)
            S.append(r); V.append(h["vn"] / 1000)
        S, V = np.array(S), np.array(V); ok = np.isfinite(S).all(1); p = np.median(S[ok], 0); d = np.median(-np.diff(S[ok], axis=1) * V[ok, None] / 0.055, 0); acc = {-info[h["match"]]["acc_slide"] for h in H if info[h["match"]]["length"] == size}
        loss = np.median((S[ok, 0] - S[ok, -1]) * V[ok]); print(f"   {y}, {size // 1000} m, {ok.sum()} hits: speeds {' '.join(f'{100 * x:.0f}' for x in p)} %;  braking between the windows {' '.join(f'{x:.2f}' for x in d)} m/s2;  loss {loss:.2f} m/s, with {min(acc):.2f} m/s2 over after {loss / min(acc):.2f} s")
