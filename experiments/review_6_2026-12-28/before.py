"""Review 6: where does the REST of the lead before the hit come from?  (when.py, part WHY: the rolling friction explains 11.5 of 19.2 mm in 2025 and 2.3 of 9.0 mm in 2026.)
Analysis after the tests on known hits, published constants, no learning; nothing is chosen with it.  Rules, written before the first run (2026-12-28):
Before the hit the two filters differ in three things only: the rolling friction (a0, k, s_l, q_mu), the noise (sigma, q) and the START: the slip filter allows that the ball still slides when it is first seen (s_m, s0) and lets its spin wander (q_w).
  R      rolling filter, published                      R+f    ... with the rolling friction of the slip filter              R+f+n  ... and with its noise
  S      slip filter, published                         S-s    ... that must start rolling: s_m = 0, s0 = 0                   S-s-w  ... and whose spin cannot wander (q_w = 0): this is then the rolling filter with the constants of S until the hit
Check of the program: before the hit R+f+n and S-s-w must agree (same law, same constants); allowed difference 1 mm, because the start still has the 0.02 m/s and the slip filter has a spin state.
The paper may say "the rest comes from the start" only if S - (S-s) covers at least half of the rest at both events.  Everything is reported.
Run from ball_estimation/, both events side by side: python3 -W ignore -B experiments/review_6_2026-12-28/before.py 2025|2026"""
from pathlib import Path
__file__ = str(Path(__file__).with_name("when.py").resolve()); src = Path(__file__).read_text(); exec(compile(src.split('\nif PART != "clock":')[0], __file__, "exec"))
P = [window(D, *w) for w in T.PARTS.values()]; S, Q = TH["slip"], TH["rolling"]; f = {k: S.get(k, 0) for k in ("a0", "k", "s_l", "q_mu")}; n = {k: S[k] for k in ("sigma", "q")}
V = {"R": (Q, 0), "R+f": (Q | f, 0), "R+f+n": (Q | f | n, 0), "S": (S, 1), "S-s": (S | dict(s_m=0.0, s0=0.0), 1), "S-s-w": (S | dict(s_m=0.0, s0=0.0, q_w=0.0), 1)}
print(f"\n{YEAR}: mean error 0.5 s ahead (mm)      " + "  ".join(f"{k:>16s}" for k in T.PARTS) + "       all"); M = {}
for k, (th, slip) in V.items(): e = [err(th, d, "slip" if slip else "rolling") for d in (*P, D)]; M[k] = e; print(f"  {k:36s}" + "  ".join(f"{np.nanmean(x):16.1f}" for x in e[:3]) + f"  {np.nanmean(e[3]):8.1f}", flush=True)
b = [np.nanmean(M[k][0]) for k in V]; lead = b[0] - b[3]
print(f"  lead before the hit {lead:.1f} mm; friction {b[0] - b[1]:.1f}; friction and noise {b[0] - b[2]:.1f}; the start (S-s minus S) {b[4] - b[3]:.1f}; start and wandering spin (S-s-w minus S) {b[5] - b[3]:.1f}; check R+f+n minus S-s-w {b[2] - b[5]:+.1f}")
for x, y in (("S-s", "S"), ("S-s-w", "S")): c = T.compare(M[x][0], M[y][0], m); print(f"  {x} minus {y} before the hit: {c['difference']:+.1f} [{c['low']:+.1f}, {c['high']:+.1f}] mm")
