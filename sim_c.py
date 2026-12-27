"""Simulator C: a free 3-D ball in MuJoCo's own contact physics (plan 2026-12-23, step 2; checks: experiments/step_9a_check_sim_c.py).

What MuJoCo does (not our equations): floor, wall and arm-base contact, Coulomb friction, restitution, spin, hops.
What we add: only the rolling resistance, as a torque against the spin proportional to the floor force, same law and range as physics B
(deceleration a0 (1 + k |v|)).  MuJoCo's own rolling friction shares one cone with sliding friction and makes the ball creep by ~4 %.
As in rigid-body engines, this torque also acts while the ball SLIDES: the slip decays with 3.5 (mu_s g - a_r), in physics B with 3.5 mu_s g
(there rolling resistance starts only when the ball rolls).  This is the whole difference to B without bounces (check "law": 0.01 mm median).

Contact settings (found without any filter, committee_review_2026-12-23.md 3.6): direct stiffness/damping for the bounce (contact ~2 ms)
and a friction time constant of 1 ms (~96 % of the Coulomb impulse).  MuJoCo couples friction and bounce, so the restitution that comes out
is lower than the one asked for: E_ASK is the INPUT range, the measured range is reported by the checks.

Same parameters, ranges and random streams as physics B, except: restitution input range E_ASK (walls) and E_ARM_ASK (arm base), a new
ball-floor restitution (needed for hops), and no speed-dependent restitution (beta: MuJoCo has none).
Collision walls and arm box are taller than the visible ones, so a hopping ball cannot leave the arena or land on the box.
"""
from dataclasses import dataclass
import numpy as np
import mujoco

G, INERTIA = 9.81, 0.4
DT, SUB = 5e-5, 40                                      # physics step (s); 40 steps = 2 ms, the time step of the other data sets
T_CONTACT, T_FRICTION = 2e-3, 1e-3
E_ASK, E_ARM_ASK, E_FLOOR_ASK = (0.60, 0.99), (0.45, 0.97), (0.40, 0.80)


@dataclass
class PhysicsC:
    mu_s: float              # ball - floor friction coefficient
    a0: float                # rolling resistance deceleration at zero speed (m/s^2)
    k: float                 # its speed dependence (s/m)
    slip0: float             # launch slip ratio: 0 = already rolling, 1 = pure sliding
    e_wall: float            # restitution ASKED for, walls
    e_arm: float             # restitution ASKED for, arm base
    e_floor: float           # restitution ASKED for, floor (hops)
    mu_w: float              # ball - wall / arm friction coefficient
    tilt: tuple              # floor-tilt acceleration (ax, ay), m/s^2


def with_physics_c(launches, rng, rng_floor):
    """Launch parameters for C.  Called with the random stream of physics B (seed 43 for the development set) it gives the SAME mu_s, a0, k,
    slip0, mu_w and tilt as set B; restitution inputs are the same draws mapped to the C ranges."""
    from launches import with_mismatch, MismatchRanges, Launch
    r = MismatchRanges(); out = []
    mp = lambda x, a, b: b[0] + (x - a[0]) / (a[1] - a[0]) * (b[1] - b[0])
    for L in with_mismatch(launches, rng):
        p = L.phys
        out.append(Launch(L.p0, L.v0, float("nan"), float("nan"), PhysicsC(
            p.mu_s, p.a0, p.k, p.slip0, mp(p.e_wall, r.e_wall, E_ASK), mp(p.e_arm, r.e_arm, E_ARM_ASK),
            float(rng_floor.uniform(*E_FLOOR_ASK)), p.mu_w, p.tilt)))
    return out


def solref(e, tc=T_CONTACT):
    """MuJoCo direct format (-stiffness, -damping) of a linear spring-damper with restitution e and contact time tc."""
    z = -np.log(e) / np.hypot(np.pi, np.log(e)); w = np.pi / (tc * np.sqrt(1.0 - z * z))
    return f"{-w * w:.8g} {-2.0 * z * w:.8g}"


def build_model(ph, L, r, mass, arm=None, dt=DT):
    """L: inner wall face (m).  arm: (cx, cy, hx, hy) of the base box (true size) or None."""
    pair = lambda name, mu, e: (f'<pair geom1="ball" geom2="{name}" condim="3" friction="{mu} {mu} .0001 .0001 .0001" '
                                f'solreffriction="{T_FRICTION} 1" solref="{solref(e)}" solimp=".99 .99 .0001"/>')
    off = 'contype="0" conaffinity="0"'
    walls = "".join(f'<geom name="w{i}" type="box" pos="{x} {y} .5" size="{sx} {sy} .5" {off}/>' for i, (x, y, sx, sy) in enumerate(
        ((L + .1, 0, .1, L + .2), (-L - .1, 0, .1, L + .2), (0, L + .1, L + .2, .1), (0, -L - .1, L + .2, .1))))
    box = "" if arm is None else f'<geom name="arm" type="box" pos="{arm[0]} {arm[1]} .5" size="{arm[2]} {arm[3]} .5" {off}/>'
    return mujoco.MjModel.from_xml_string(f"""<mujoco><option timestep="{dt}" gravity="{ph.tilt[0]} {ph.tilt[1]} {-G}" cone="elliptic"
      impratio="20" integrator="implicitfast"/><worldbody><geom name="floor" type="plane" size="5 5 .1" {off}/>{walls}{box}
      <body name="ball" pos="0 0 {r}"><freejoint/><geom name="ball" type="sphere" size="{r}" mass="{mass}" {off}/></body></worldbody>
      <contact>{pair("floor", ph.mu_s, ph.e_floor)}{"".join(pair(f"w{i}", ph.mu_w, ph.e_wall) for i in range(4))}
      {"" if arm is None else pair("arm", ph.mu_w, ph.e_arm)}</contact></mujoco>""")


def simulate(launch, L=1.25, r=0.03, mass=0.1, arm=(-0.041, 0.0, 0.113, 0.095), T=10.0, dt=DT):
    """Truth every 2 ms: t, pos (x, y, z), vel (vx, vy, vz), spin (world frame, rad/s), and the wall/arm contacts as
    (time, axis, side, source) like the other data sets (source 0 = wall, 1 = arm base).  A ball at rest is not simulated further."""
    ph = launch.phys; m = build_model(ph, L, r, mass, arm, dt); d = mujoco.MjData(m); step = mujoco.mj_step
    sub = int(round(SUB * DT / dt)); n = int(round(T / (sub * dt))); bid = m.body("ball").id
    v0 = np.asarray(launch.v0, float); d.qpos[:3] = *launch.p0, r; d.qvel[:2] = v0
    d.qvel[3:5] = (1.0 - ph.slip0) * np.array([-v0[1], v0[0]]) / r
    mujoco.mj_forward(m, d)
    q, u, acc, spin, tau = d.qpos, d.qvel, d.qacc, d.cvel[bid], d.xfrc_applied[bid]      # views; spin = world-frame angular velocity
    P, V, W, hits, touch, w = np.empty((n, 3)), np.empty((n, 3)), np.empty((n, 3)), [], (0, 0, 0), np.empty(3)
    lim, tq, stop = L - r, (1.0 + INERTIA) * mass * r, r / dt / (1.0 + 1.0 / INERTIA)
    a0, k, still = ph.a0, ph.k, 0
    cx, cy, hx, hy = (0., 0., -9., -9.) if arm is None else arm
    for i in range(n):
        for _ in range(sub):
            x, y = float(q[0]), float(q[1])
            sx = 1 if x > lim else -1 if x < -lim else 0; sy = 1 if y > lim else -1 if y < -lim else 0
            gx, gy = max(abs(x - cx) - hx, 0.0), max(abs(y - cy) - hy, 0.0)
            now = (sx, sy, 1 if gx * gx + gy * gy < r * r else 0)
            if now != touch:                                # a contact with a wall or the arm box starts or ends
                if sx and not touch[0]: hits.append((d.time, 0, sx, 0))
                if sy and not touch[1]: hits.append((d.time, 1, sy, 0))
                if now[2] and not touch[2]:
                    hits.append((d.time, 0, 1 if x > cx else -1, 1) if gx >= gy else (d.time, 1, 1 if y > cy else -1, 1))
                touch = now
            wx, wy = float(spin[0]), float(spin[1]); wh = (wx * wx + wy * wy) ** 0.5
            load = float(acc[2]) / G + 1.0                  # floor force / weight (last step); a sliding ball chatters, so on/off is wrong
            if load > 0.0 and wh > 1e-9:                    # rolling resistance ~ floor force, never more than what stops the spin
                c = tq * min(load * a0 * (1.0 + k * (float(u[0]) ** 2 + float(u[1]) ** 2) ** 0.5), wh * stop) / wh
                tau[3] = -c * wx; tau[4] = -c * wy
            else: tau[3] = tau[4] = 0.0
            step(m, d)
        P[i], V[i] = q[:3], u[:3]; mujoco.mju_rotVecQuat(w, u[3:6], q[3:7]); W[i] = w
        still = still + 1 if abs(V[i]).max() < 1e-3 and abs(w).max() * r < 1e-3 else 0
        if still >= 50:                                     # at rest for 0.1 s
            P[i + 1:], V[i + 1:], W[i + 1:] = P[i], 0.0, 0.0; break
    return dict(t=(np.arange(n) + 1) * sub * dt, pos=P, vel=V, spin=W, bounces=np.array(hits, float).reshape(-1, 4))
