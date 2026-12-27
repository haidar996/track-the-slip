#!/usr/bin/env python3
"""Step 2 of the plan (2026-12-23): checks of simulator C (sim_c.py) against theory.  No filter, no camera.

  python3 experiments/step_9a_check_sim_c.py floor     # sliding, rolling, time to re-roll, tilt, energy              (~20 s)
  python3 experiments/step_9a_check_sim_c.py bounce    # restitution and wall friction that really come out            (~20 s)
  python3 experiments/step_9a_check_sim_c.py dt        # half the physics step, 45 development launches                (~40 s)
  python3 experiments/step_9a_check_sim_c.py law DIR   # launches without bounce against the closed-form slide-then-roll law (~10 s)
  python3 experiments/step_9a_check_sim_c.py pair DIR  # C or D against physics B, launch by launch                    (~10 s)
  python3 experiments/step_9a_check_sim_c.py truth DIR # statistics of all launches written by step_9b_make_truth.py   (~10 s)
"""
import sys
from multiprocessing import Pool
from pathlib import Path
import mujoco
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root))
import sim_c
from sim_c import PhysicsC, G
from arena_sim import Arena
from launches import Launch, sample_launches

R = 0.03


def go(ph, p0, v0, T, L=1.25, arm=None, dt=sim_c.DT):
    return sim_c.simulate(Launch(np.array(p0, float), np.array(v0, float), np.nan, np.nan, ph), L=L, arm=arm, T=T, dt=dt)


def energy_gain(p, v, w, tilt=(0., 0.), arm=(-.041, 0., .113, .095)):
    """Largest increase of the energy (translation + spin + height) between two samples without contact, % of the start kinetic energy.  Samples in
    contact are skipped: there, part of the energy is stored in MuJoCo's contact spring and comes back."""
    p, v, w = (np.asarray(a, float) for a in (p, v, w)); K = .5 * (v ** 2).sum(1) + .2 * R * R * (w ** 2).sum(1); E = K + G * (p[:, 2] - R) - p[:, :2] @ np.asarray(tilt)
    d = np.hypot(np.maximum(np.abs(p[:, 0] - arm[0]) - arm[2], 0), np.maximum(np.abs(p[:, 1] - arm[1]) - arm[3], 0))
    free = (np.abs(p[:, :2]).max(1) < 1.22) & (d > R) & (p[:, 2] > R - 2e-6); return 100 * max(0., float(np.diff(E[free]).max())) / K[0]


def ok(name, got, want, tol, unit=""):
    good = abs(got - want) <= tol
    print(f"  {'ok  ' if good else 'FAIL'} {name:58s} {got:9.4f}  theory {want:9.4f} {unit}", flush=True)
    return good


def floor():
    res = []
    for mu, a0 in ((.15, .1), (.25, .45), (.40, .8)):         # sliding: deceleration, time to re-roll (rolling torque also acts while sliding)
        o = go(PhysicsC(mu, a0, 0., 1., .8, .8, .6, .2, (0., 0.)), (0, 0), (2., 0.), 2., L=50.)
        slip = o["vel"][:, 0] - R * o["spin"][:, 1]; n = int(np.argmax(slip < .02))
        res += [ok(f"sliding deceleration, mu_s {mu}", (o["vel"][5, 0] - o["vel"][n - 5, 0]) / (o["t"][n - 5] - o["t"][5]), mu * G, .02 * mu * G, "m/s2"),
                ok(f"time to re-roll, mu_s {mu} a0 {a0}", o["t"][n], (2. - .02) / (3.5 * (mu * G - a0)), .01, "s")]
    for v, a0, k in ((.5, .1, 0.), (2., .45, .05), (5., .8, .1)):                     # rolling: v(t) with a0 (1 + k v)
        o = go(PhysicsC(.25, a0, k, 0., .8, .8, .6, .2, (0., 0.)), (0, 0), (v, 0.), 1., L=50.)
        t = o["t"][-1]; th = v - a0 * t if k == 0 else ((1 + k * v) * np.exp(-a0 * k * t) - 1) / k
        res.append(ok(f"speed after 1 s of rolling, v0 {v} a0 {a0} k {k}", o["vel"][-1, 0], th, .01, "m/s"))
    g_t = G * np.sin(np.radians(.15))
    o = go(PhysicsC(.25, .1, 0., 0., .8, .8, .6, .2, (g_t, 0.)), (0, 0), (0., 0.), 3., L=50.); res.append(ok("ball at rest on a 0.15 deg tilt moves", 1000 * o["pos"][-1, 0], 0., .5, "mm"))
    o = go(PhysicsC(.25, .1, 0., 0., .8, .8, .6, .2, (0., g_t)), (0, 0), (2., 0.), 1., L=50.)
    res.append(ok("sideways speed after 1 s on the tilt (5/7 g sin)", o["vel"][-1, 1], 5 / 7 * g_t - .1 * .5 * (5 / 7 * g_t) / 2., .001, "m/s"))
    worst = 0.
    for a in (10., 35., 80.):                                  # energy (translation + spin + height) never grows, 4 m/s, many bounces
        o = go(PhysicsC(.3, .1, 0., .3, .95, .95, .7, .3, (0., 0.)), (.5, .3), 4. * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]), 3., arm=(-.041, 0, .113, .095))
        worst = max(worst, energy_gain(o["pos"], o["vel"], o["spin"]))
    res.append(ok("largest energy gain between contacts, % of the start", worst, 0., .5, "%"))
    print(f"floor: {sum(res)}/{len(res)} ok")


def bounce():
    print("restitution asked -> measured, and wall friction impulse as % of Coulomb / sticking theory (18 bounces each: mu_w .1 .2 .3, 0 45 70 deg, 1.5 and 4 m/s)")
    law = []
    for e in (.60, .70, .80, .90, .99):
        E, F = [], []
        for mw in (.1, .2, .3):
            for ang in (0., 45., 70.):
                for sp in (1.5, 4.):
                    a = np.radians(ang); v = sp * np.array([np.cos(a), np.sin(a)])
                    o = go(PhysicsC(.25, .1, 0., 0., e, .8, .6, mw, (0., 0.)), (1.22 - .02 * np.cos(a) - .002, 0.), v, .9 if ang < 60 else .6, arm=None)
                    n = np.flatnonzero(o["vel"][:, 0] < 0)[0] + 1; b = n - 5       # 2 ms samples just before and just after the contact
                    vi, vo, wi, wo = o["vel"][max(b, 0)], o["vel"][n], o["spin"][max(b, 0)], o["spin"][n]
                    em = -vo[0] / vi[0]; q = .4 * R * np.linalg.norm((wo - wi)[1:]); s = np.hypot(vi[1], vi[0])
                    E.append(em); F.append(100 * q / min(mw * (1 + em) * vi[0], s * 2 / 7))
                    slip = np.hypot(o["vel"][:, 0] - R * o["spin"][:, 1], o["vel"][:, 1] + R * o["spin"][:, 0]); k = np.flatnonzero(slip[n:] > .02)
                    j = n + (k[-1] + 1 if len(k) else 0)
                    if j < len(slip): law.append((o["vel"][j, 0] - (5 * vo[0] + 2 * R * wo[1]) / 7) / vi[0])
        print(f"  asked {e:.2f}: measured median {np.median(E):.2f} (range {min(E):.2f} - {max(E):.2f}) | friction median {np.median(F):4.0f} % (range {min(F):.0f} - {max(F):.0f} %)", flush=True)
    law = np.abs(law); print(f"slide-then-roll law, speed once rolling again: error median {np.median(law):.3f}, max {law.max():.3f} of the impact speed ({len(law)} bounces)")


def truth(d):
    F = sorted(Path(d).glob("launch_????.npz")); e, eb, hop, top, sl, out, gain, end = [], [], [], [], [], [], [], []
    for f in F:
        z = np.load(f); p, v, w, t, b = z["pos3"], z["vel3"], z["spin"], z["t_phys"], z["bounces"]
        ph = {k[5:]: z[k] for k in z.files if k.startswith("phys_")}; out.append(np.abs(p[:, :2]).max())
        for tb, ax, side, src in b:
            i = np.searchsorted(t, tb); ax = int(ax)
            if 3 < i < len(t) - 4:
                vi, vo = v[i - 2, ax], v[i + 2, ax]
                if abs(vi) > .3 and vi * vo < 0: (e if src == 0 else eb).append(-vo / vi)
        hop.append(1000 * (p[:, 2].max() - R)); slip = np.hypot(v[:, 0] - R * w[:, 1], v[:, 1] + R * w[:, 0]); mv = np.hypot(v[:, 0], v[:, 1]) > .05
        sl.append((slip[mv] > .05).mean() if mv.any() else np.nan); top.append((p[:, 2] > R + .002)[mv].mean() if mv.any() else np.nan)
        gain.append(energy_gain(p, v, w, ph["tilt"])); end.append(np.hypot(*v[-1, :2]))
    q = lambda x, s="{:.2f}": " / ".join(s.format(y) for y in np.nanpercentile(x, (5, 50, 95)))
    print(f"{len(F)} launches in {Path(d).name}")
    print(f"  wall restitution measured, 5 / 50 / 95 %: {q(e)}  ({len(e)} hits > 0.3 m/s; physics B parameter range 0.55 - 0.95)")
    if eb: print(f"  arm restitution measured,  5 / 50 / 95 %: {q(eb)}  ({len(eb)} hits; physics B parameter range 0.40 - 0.90)")
    print(f"  highest hop per launch, mm, 5 / 50 / 95 %: {q(hop, '{:.0f}')}, max {max(hop):.0f}; share of the moving time > 2 mm above the floor: {100 * np.nanmean(top):.1f} %")
    print(f"  share of the moving time spent sliding (slip > 0.05 m/s): {100 * np.nanmean(sl):.1f} %")
    print(f"  farthest |x| or |y|: {max(out):.4f} m (wall limit for the centre 1.22); left the arena: {sum(o > 1.25 for o in out)}; not finite: {sum(not np.isfinite(o) for o in out)}")
    print(f"  largest energy gain between contacts: median {np.median(gain):.3f} %, max {max(gain):.3f} % of the start energy; still moving at the end: {sum(x > .02 for x in end)}")


def pair(d):
    """Set d (C or D) against the stored physics-B development data, launch by launch."""
    B = root / "outputs" / "raw_60hz_h3_f49_sq480_with_arm_mismatch"; o = []; stop = lambda v: 0.002 * (np.flatnonzero(np.hypot(*v.T) > .05)[-1] + 1) if (np.hypot(*v.T) > .05).any() else 0.
    for f in sorted(Path(d).glob("launch_????.npz")):
        c, b = np.load(f), np.load(B / f.name); x, y = c["pos3"], b["pos"]; e = 1000 * np.hypot(*(x[:, :2] - y).T)
        same = np.allclose(b["p0"], c["p0"]) and np.allclose(b["v0"], c["v0"]) and all(np.isclose(float(b["phys_" + q]), float(c["phys_" + q])) for q in ("mu_s", "a0", "slip0", "mu_w"))
        box = np.hypot(np.maximum(np.abs(x[:, 0] + .041) - .113, 0), np.maximum(np.abs(x[:, 1]) - .095, 0)).min(); o.append((same, len(b["bounces"]), len(c["bounces"]), e[249], e[499], stop(b["vel"]), stop(c["vel3"][:, :2]), 1000 * (R - box)))
    o = np.array(o, float); print(f"  same start and same physics draws as B: {int(o[:, 0].sum())} of {len(o)}")
    print(f"  bounces per launch, B / this set: {o[:, 1].mean():.2f} / {o[:, 2].mean():.2f}; without any bounce {int((o[:, 1] == 0).sum())} / {int((o[:, 2] == 0).sum())} launches; time until the ball stops, median {np.median(o[:, 5]):.2f} / {np.median(o[:, 6]):.2f} s")
    print(f"  position difference to B: after 0.5 s median {np.median(o[:, 3]):.1f}, 90 % {np.percentile(o[:, 3], 90):.0f} mm; after 1 s median {np.median(o[:, 4]):.1f}, 90 % {np.percentile(o[:, 4], 90):.0f} mm")
    if "phys_e_arm" in np.load(f).files: print(f"  arm base: {int((o[:, 7] > 0).sum())} launches touch it, deepest press {o[:, 7].max():.2f} mm")


def law(d):
    """Launches without any bounce against a closed-form law, integrated here with a 0.1 ms step (1 s of motion).  'with': the rolling torque also
    brakes the spin while the ball slides (what C does: slip decays with 3.5 (mu_s g - a_r)); 'without': only once it rolls (physics B and D;
    D has no speed dependence of the rolling resistance, k = 0)."""
    Z = [z for z in (np.load(f) for f in sorted(Path(d).glob("launch_????.npz"))) if len(z["bounces"]) == 0]; g = lambda k: np.array([float(z["phys_" + k]) if "phys_" + k in z.files else 0. for z in Z])
    mu, a0, k, s0 = map(g, ("mu_s", "a0", "k", "slip0")); T = np.array([z["phys_tilt"] for z in Z]); C = np.array([z["pos3"][:500, :2] for z in Z]); h = 1e-4
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    for name, on in (("with", 1.), ("without", 0.)):
        p = np.array([z["p0"] for z in Z]); v = np.array([z["v0"] for z in Z]); c = (1 - s0)[:, None] * v; P = []      # c = rolling part: surface speed of the spin
        for i in range(10000):
            u = v - c; su = np.linalg.norm(u, axis=1); ar = (a0 * (1 + k * np.linalg.norm(v, axis=1)))[:, None]; sl = (su > 3.5 * mu * G * h)[:, None]
            vs = v + h * (T - (mu * G)[:, None] * unit(u)); cs = c + h * (2.5 * (mu * G)[:, None] * unit(u) - 3.5 * on * ar * unit(c))
            vr = (v * 5 + c * 2) / 7; sp = np.linalg.norm(vr, axis=1, keepdims=True); vr = vr * np.maximum(1 - ar * h / np.maximum(sp, 1e-12), 0) + h * 5 / 7 * T * (sp > ar * h)
            w = v; v = np.where(sl, vs, vr); c = np.where(sl, cs, vr); p = p + h * (w + v) / 2
            if i % 20 == 19: P.append(p)
        e = 1000 * np.linalg.norm(np.array(P).transpose(1, 0, 2) - C, axis=2)[:, -1]
        print(f"  {len(Z)} launches without bounce, law {name:7s} rolling torque while sliding: position error after 1 s median {np.median(e):.2f}, 90 % {np.percentile(e, 90):.2f}, max {e.max():.2f} mm")


def _dt(i):
    ar = Arena(mujoco.MjModel.from_xml_path(str(root / "scenes" / "arena.xml")))
    L = sim_c.with_physics_c(sample_launches(np.random.default_rng(42), ar, k=10), np.random.default_rng(43), np.random.default_rng([43, 1]))[i]
    a, b = (sim_c.simulate(L, T=1.0, dt=x)["pos"][:, :2] for x in (sim_c.DT, sim_c.DT / 2)); return np.r_[1000 * np.linalg.norm(a - b, axis=1)[[249, 499]], i]


def dt():
    """Half the physics step: how far do the balls move apart?  45 development launches, every 11th."""
    with Pool(3) as pool: o = np.array(pool.map(_dt, range(5, 500, 11), chunksize=1))
    for c, h in ((0, .5), (1, 1.)): print(f"  step {1e6 * sim_c.DT:.0f} us against {5e5 * sim_c.DT:.0f} us, {len(o)} launches, position difference after {h} s: median {np.median(o[:, c]):.2f}, 90 % {np.percentile(o[:, c], 90):.2f}, max {o[:, c].max():.2f} mm")


if __name__ == "__main__":
    {"floor": floor, "bounce": bounce, "dt": dt}[sys.argv[1]]() if len(sys.argv) == 2 else {"truth": truth, "law": law, "pair": pair}[sys.argv[1]](sys.argv[2])
