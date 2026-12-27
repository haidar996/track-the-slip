"""Are there enough CORNER BALLS in the public matches for a test of the spin memory on real balls?  (Review of 2026-12-27, weak point 1.)

A corner ball hits a second, perpendicular wall while it still SLIDES from the first bounce.  In simulator C this is the only place where the memory clearly beats a learned constant slip
(where.py: 57.3 against 89.2 mm, difference -31.9 [-51.4, -16.0], 23 launches, so the spread per ball is about 43 mm).
Uses only the positions and times of the 52 matches on disk, and the slide time that our law predicts.  NO filter runs on these balls and no forecast error is computed, so nothing of a later test is seen.

Rules (as in the locked tests): first contact at least 0.6 m/s, ball rolls before it, ball seen (80 % before, 70 % between and 0.5 s after), no robot within 20 cm and no goal within 10 cm, both turns within 10 cm of a wall.
Run with: python3 -B corner_balls.py"""
import sys, os, json, glob, ctypes; sys.dont_write_bytecode = True
from pathlib import Path
R0 = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R0 / "experiments/real_ball"), str(R0)]
import numpy as np, slipkf as K
from wall_hits import tracks
from read_matches import walls_of
from real_data import contacts
GAP, FAST, SLIDES = 0.5, 0.6, 0.1; read = lambda p: json.loads(Path(p).read_text())
NUM = {"2026": read(R0 / "experiments/real_ball/locked_numbers.json")["slip+mu"]["numbers"],
       "2025": min((read(R0 / f"outputs/real_ball_2025/learned/none_s{j}.json") for j in range(3)), key=lambda r: r["train_mm"])["numbers"]}
NUM["2025"] = {k: v for k, v in NUM["2025"].items() if k in K.SPEC}; GEO = K.geometry(6.0, None)


def slip_left(year, v1, v2, gap):
    """A ball rolls into wall 1 with v1 (and v2 along it): which share of its speed is still slip when it reaches wall 2?  Our law with the numbers learned on the balls of that year."""
    gap = max(gap, 0.005)                                                                                                    # both contacts in the same picture: the ball has just left wall 1
    s = np.array([6.0 - 0.002 * v1, 0.0, v1, v2, -v2, v1, 0.0, np.log(NUM[year]["a0"]), 0.0]); n = max(1, round((gap + 0.002) / 0.001))
    K._core.slipkf_move(K._p(s), ctypes.c_double(gap + 0.002), n, K._p(K._th(NUM[year])), K._p(GEO), 1); return np.hypot(s[2] - s[5], s[3] + s[4]) / max(np.hypot(s[2], s[3]), 1e-6)


def pairs(f):
    z = np.load(f); E, info, out = z["events"], json.loads(str(z["info"])), []; best = {}
    for r in E:
        if int(r[0]) not in best or r[6] > best[int(r[0])][6]: best[int(r[0])] = r                                      # one view per arrival
    L = sorted(best.values(), key=lambda r: r[1])
    for i, a in enumerate(L):
        for b in L[i + 1:]:
            if b[1] - a[1] > GAP: break
            if (a[2] < 2) != (b[2] < 2): out.append((b[1] - a[1], a[5] / 1000, b[5] / 1000, int(a[2]), int(b[2]), int(a[0])))
    return z, info, len(L), out


def rules(z, info, gap, v1, wa, wb, ea):
    """None: no track covers both contacts.  Else the list of broken rules."""
    W, rb, B, R, E = walls_of(info), info["ball_radius"] or 21.5, z["balls"], z["robots"], z["events"]; ta = E[E[:, 0] == ea][0, 1]; best = None
    for c in np.unique(E[E[:, 0] == ea][:, 3]):
        b = B[(B[:, 0] == ea) & (B[:, 2] == c)][:, 1:]
        for r in tracks(b):
            t, q = b[r, 0], b[r, 2:4]
            if t[0] > ta - 0.1 or t[-1] < ta + gap: continue
            dt = np.median(np.diff(np.unique(b[:, 0]))); seen = [((t >= lo - 1e-3) & (t <= hi + 1e-3)).sum() * dt / (hi - lo + dt) for lo, hi in ((ta - 0.25, ta), (ta, ta + gap), (ta + gap, ta + gap + 0.5))]
            if best is None or sum(seen) > best[0]: best = (sum(seen), t, q, seen)
    if best is None: return None
    _, t, q, seen = best; near = lambda w, T: np.min(np.abs((W[w][3] - rb) - W[w][1] * q[(t > T - 0.04) & (t < T + 0.04), W[w][0]]), initial=999); pre = (t >= ta - 0.25) & (t < ta - 1e-3)
    if pre.sum() >= 8: a = np.polyfit(t[pre] - ta, q[pre], 2); brake = 2 * a[0] @ a[1] / np.hypot(*a[1]) / 1000
    else: brake = np.nan
    rr = R[R[:, 0] == ea][:, 1:]; bad = contacts(np.c_[rr[:, 0] - ta, rr[:, 1:]], t - ta, q, info)
    ok = dict(seen=seen[0] > 0.8 and seen[1] > 0.7 and seen[2] > 0.7, robot=not ((bad > -0.25) & (bad < gap + 0.5)).any(), rolls=-1 < brake < 0.4, place=near(wa, ta) < 100 and near(wb, ta + gap) < 100, fast=v1 >= FAST)
    return [k for k, v in ok.items() if not v]


if __name__ == "__main__":
    F = sorted(f for d in ("real_ball", "real_ball_test", "real_ball_2025") for f in glob.glob(str(R0 / f"outputs/{d}/20*.npz"))); n, rows = 0, []
    for f in F:
        z, info, k, P = pairs(f); n += k; name = os.path.basename(f)
        for gap, v1, v2, wa, wb, ea in P: rows.append((name[:4], name[8:30], gap, v1, v2, slip_left(name[:4], v1, v2, gap), rules(z, info, gap, v1, wa, wb, ea)))
    print(f"{len(F)} matches, {n} arrivals, {len(rows)} pairs of contacts with two perpendicular walls within {GAP} s")
    for r in sorted(rows, key=lambda r: r[2]): print(f"   {r[0]} {r[1]:22s} gap {r[2]:.2f} s, {r[3]:.2f} and {r[4]:.2f} m/s, slip left at wall 2: {100 * r[5]:3.0f} % | {'no track over both contacts' if r[6] is None else 'usable' if not r[6] else 'not: ' + ', '.join(r[6])}")
    use = [r for r in rows if r[6] == []]; hard = [r for r in use if r[5] > SLIDES]; most = [r for r in rows if r[5] > SLIDES and r[3] >= FAST]
    print(f"usable (all rules): {len(use)}; usable and still sliding at wall 2 = corner balls: {len(hard)}; sliding at wall 2 if every rule except the speed is dropped (upper bound): {len(most)}")
    g = 31.9; s = (51.4 - 16.0) / 3.92 * np.sqrt(23)
    for text, need in ((f"gain and spread as in simulator C ({g:.0f} mm, {s:.0f} mm)", ((1.645 + 0.842) * s / g) ** 2), ("gain 25 mm, spread 70 mm (real balls scatter more)", ((1.645 + 0.842) * 70 / 25) ** 2)):
        print(f"   {text}: {np.ceil(need):.0f} corner balls for a power of 80 % = {need / (len(hard) / len(F)):.0f} matches at the strict rate, {need / (len(most) / len(F)):.0f} at the upper bound")
