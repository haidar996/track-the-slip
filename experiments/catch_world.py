#!/usr/bin/env python3
"""Step 7: arm, hand and ball in one MuJoCo model, for the closed-loop catch test (step_14a_catch.py).

Arm       the teammate's scene (mjx_scene.xml, torque motors), their computed-torque PID, torque limits.
Ball      the physics of simulator C (sim_c.py): the same contacts with floor, walls and arm base, the same rolling resistance, the parameters of the launch.
Hand      real limits of the Franka hand: each finger closes with at most 0.05 m/s and 70 N.  Ball - finger friction 1.0 (rubber), ball - palm 0.3.
Two models: a fast one for the approach (1 ms steps, the ball follows the recording and cannot be touched) and the full one for the grasp (0.1 ms steps).

  python3 experiments/catch_world.py ball        the ball alone must repeat the recorded launches of C
  python3 experiments/catch_world.py tolerance [0.3,1.0]   the hand waits, the ball rolls in with an error across the hand or in time: is it lifted?  [ball speeds, m/s]"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments"), str(root.parent)]
import mujoco, pinocchio as pin
from shared import franka_common as FR
import sim_c as S

READY = np.array([0, 0.3, 0, -1.57079, 0, 2.0, -0.7853])                    # resting pose of the teammate's scripts
CAM = np.array([0.0, 0.0, 3.0]); R, MASS, WALL, BASE = 0.03, 0.1, 1.25, (-0.041, 0.0, 0.113, 0.095)
DT, DT_GRASP, OPEN, V_FINGER, F_GRIP, KV = 1e-3, 1e-4, 0.04, 0.05, 70.0, 2000.0          # control step, physics step of the grasp model, finger opening (m), finger speed (m/s), grip force (N), gain of the finger drive (N s/m)


def finger_drive(m):
    """The fingers as a motor with a speed limit and a force limit: force = KV (wanted speed - speed), at most F_GRIP.  When the ball blocks the fingers, the force
    rises to F_GRIP at once; without a ball they never move faster than V_FINGER."""
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST; m.actuator_gainprm[7, 0] = KV; m.actuator_biastype[7] = mujoco.mjtBias.mjBIAS_AFFINE; m.actuator_biasprm[7, :3] = 0, 0, -KV
    m.actuator_ctrllimited[7] = m.actuator_forcelimited[7] = 1; m.actuator_ctrlrange[7] = -V_FINGER, V_FINGER; m.actuator_forcerange[7] = -F_GRIP, F_GRIP; return m


def grasp_model():
    """The teammate's scene plus the ball, walls and arm-base box of C.  The ball touches only what is listed in the contact pairs."""
    G = mujoco.mjtGeom; sp = mujoco.MjSpec.from_file(str(FR.ASSETS_DIR / "mjx_scene.xml")); w = sp.worldbody; hand = []
    for side in ("left_finger", "right_finger"):
        for k, g in enumerate(g for g in sp.body(side).geoms if g.type == G.mjGEOM_BOX): g.name = f"{side}_box{k}"; hand.append((g.name, 1.0))
    palm = next(g for g in sp.body("hand").geoms if g.type == G.mjGEOM_MESH and g.meshname == "hand_c"); palm.name = "palm"; hand.append(("palm", 0.3))
    off = dict(contype=0, conaffinity=0, group=4)
    for i, (x, y, sx, sy) in enumerate(((WALL + .1, 0, .1, WALL + .2), (-WALL - .1, 0, .1, WALL + .2), (0, WALL + .1, WALL + .2, .1), (0, -WALL - .1, WALL + .2, .1))): w.add_geom(name=f"w{i}", type=G.mjGEOM_BOX, pos=[x, y, .5], size=[sx, sy, .5], **off)
    w.add_geom(name="base_box", type=G.mjGEOM_BOX, pos=[BASE[0], BASE[1], .5], size=[BASE[2], BASE[3], .5], **off)
    b = w.add_body(name="ball", pos=[0, 0, R]); b.add_freejoint(); b.add_geom(name="ball", type=G.mjGEOM_SPHERE, size=[R, 0, 0], mass=MASS, contype=0, conaffinity=0, rgba=[0, 1, 0, 1])
    imp = [.99, .99, .0001, .5, 2]
    for n in ("floor", "w0", "w1", "w2", "w3", "base_box"): sp.add_pair(name=f"p_{n}", geomname1="ball", geomname2=n, condim=3, friction=[.2, .2, 1e-4, 1e-4, 1e-4], solreffriction=[S.T_FRICTION, 1], solimp=imp)
    for n, mu in hand: sp.add_pair(name=f"p_{n}", geomname1="ball", geomname2=n, condim=4, friction=[mu, mu, .005, 1e-4, 1e-4], solref=[.002, 1], solimp=[.95, .99, .001, .5, 2])
    m = sp.compile(); o = m.opt; o.timestep, o.cone, o.impratio, o.iterations, o.ls_iterations, o.noslip_iterations = DT_GRASP, mujoco.mjtCone.mjCONE_ELLIPTIC, 20, 50, 50, 0; return m


class World:
    def __init__(self):
        self.fast = mujoco.MjModel.from_xml_path(str(FR.ASSETS_DIR / "mjx_scene.xml")); self.fast.opt.timestep = DT; self.full = grasp_model(); finger_drive(self.fast); finger_drive(self.full); self.data = {m: mujoco.MjData(m) for m in (self.fast, self.full)}
        self.pm = pin.buildModelFromUrdf(FR.PANDA_URDF); self.pd = self.pm.createData(); m = self.full; self.ball = m.body("ball").id; self.qb, self.vb = m.joint(m.body_jntadr[self.ball]).qposadr[0], m.joint(m.body_jntadr[self.ball]).dofadr[0]
        self.pair = {n: m.pair(f"p_{n}").id for n in ("floor", "w0", "w1", "w2", "w3", "base_box")}; self.fingers = {m.geom(f"{s}_finger_box{k}").id: s for s in ("left", "right") for k in range(4)}; self.hand = set(self.fingers) | {m.geom("palm").id}; self.reset()

    def reset(self, q=READY):
        self.m, self.d = self.fast, self.data[self.fast]
        for m, d in self.data.items(): mujoco.mj_resetData(m, d); d.qpos[:7] = q; d.qpos[7:9] = OPEN; mujoco.mj_forward(m, d)
        self.i = np.zeros(7); self.site = {m: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper") for m in self.data}; self.arm_geom = {m: np.array([m.body_rootid[m.geom_bodyid[g]] == m.body_rootid[m.body("hand").id] for g in range(m.ngeom)]) for m in self.data}; self.opening = OPEN; self.touch = None

    @property
    def grip(self): return self.d.site_xpos[self.site[self.m]], self.d.site_xmat[self.site[self.m]].reshape(3, 3)           # position and axes (x along, y across) of the hand

    def start_grasp(self, ph, pos, vel, spin):
        """Go on in the full model; the ball starts with this state (3-D position, velocity, spin) and the physics parameters ph of the launch."""
        d0, m, d = self.d, self.full, self.data[self.full]; mujoco.mj_resetData(m, d); d.qpos[:9], d.qvel[:9], d.ctrl[:8] = d0.qpos[:9], d0.qvel[:9], d0.ctrl[:8]; q, v = self.qb, self.vb; d.qpos[q:q + 7] = [*pos, 1, 0, 0, 0]; d.qvel[v:v + 6] = [*vel, *spin]; m.opt.gravity[:] = (ph["tilt"][0], ph["tilt"][1], -S.G)
        for n, mu, e in (("floor", ph["mu_s"], ph["e_floor"]), *((f"w{i}", ph["mu_w"], ph["e_wall"]) for i in range(4)), ("base_box", ph["mu_w"], ph["e_arm"])): m.pair_friction[self.pair[n], :2] = mu; m.pair_solref[self.pair[n]] = [float(x) for x in S.solref(e).split()]
        self.ph, self.m, self.d = ph, m, d; mujoco.mj_forward(m, d)

    def ball_state(self): return self.d.qpos[self.qb:self.qb + 3].copy(), self.d.qvel[self.vb:self.vb + 3].copy()

    def torque(self, q, v, a): M, h = FR.arm_mass_bias(self.pm, self.pd, q, v, self.fast.dof_armature[:7]); return M @ a + h

    def step(self, q, v, a, finger=None):
        """One control step (1 ms): the arm follows (q, v, a).  finger: None = hold the opening, a number = go to this opening (m), "grip" = close with full force."""
        m, d = self.m, self.d; e = q - d.qpos[:7]; self.i += e * DT; M, h = FR.arm_mass_bias(self.pm, self.pd, d.qpos[:7], d.qvel[:7], m.dof_armature[:7]); d.ctrl[:7] = np.clip(M @ (a + 800 * e + 40 * (v - d.qvel[:7]) + 300 * self.i) + h, -FR.TAU_MAX, FR.TAU_MAX)
        old = self.opening
        if finger == "grip": self.opening = d.qpos[7]; u = -V_FINGER                                # close until the ball stops the fingers
        else: self.opening += np.clip((old if finger is None else finger) - old, -V_FINGER * DT, V_FINGER * DT); u = (self.opening - old) / DT + 50.0 * (old - d.qpos[7])
        d.ctrl[7] = np.clip(u, -V_FINGER, V_FINGER)
        if m is self.fast: mujoco.mj_step(m, d); return
        for _ in range(round(DT / DT_GRASP)): self.rolling(); mujoco.mj_step(m, d)
        if self.touch is None and any(d.contact[c].geom1 in self.hand or d.contact[c].geom2 in self.hand for c in range(d.ncon)): self.touch = d.time

    def rolling(self):
        """Rolling resistance of simulator C (sim_c.simulate): a torque against the spin, proportional to the floor force; not while the hand holds the ball."""
        d, k = self.d, self.vb; tau, w = d.xfrc_applied[self.ball], d.cvel[self.ball]; load = float(d.qacc[k + 2]) / S.G + 1.0; wx, wy = float(w[0]), float(w[1]); wh = (wx * wx + wy * wy) ** 0.5
        if load > 0 and wh > 1e-9 and self.touch is None: c = (1 + S.INERTIA) * MASS * R * min(load * self.ph["a0"] * (1 + self.ph["k"] * float(np.hypot(d.qvel[k], d.qvel[k + 1]))), wh * R / DT_GRASP / (1 + 1 / S.INERTIA)) / wh; tau[3], tau[4] = -c * wx, -c * wy
        else: tau[3] = tau[4] = 0.0

    def held(self):
        """Is the ball in the air and touched by both fingers?"""
        d = self.d; g = {self.fingers.get(d.contact[c].geom1) or self.fingers.get(d.contact[c].geom2) for c in range(d.ncon)}; return bool({"left", "right"} <= g and d.qpos[self.qb + 2] > R + 0.05)

    def covers(self, ball):
        """Does the arm hide the ball (centre or one of four edge points) from the camera?"""
        g = np.zeros(1, np.int32); u = (ball - CAM) / np.linalg.norm(ball - CAM); s = np.cross(u, [1.0, 0, 0]); s /= np.linalg.norm(s); w = np.cross(u, s); no = -1 if self.m is self.fast else self.ball
        for o in (np.zeros(3), s * R, -s * R, w * R, -w * R):
            v = ball + 0.98 * o - CAM; x = mujoco.mj_ray(self.m, self.d, CAM, v, None, 1, no, g)
            if x >= 0 and self.arm_geom[self.m][g[0]] and x < 1 - R / np.linalg.norm(v): return True
        return False


def physics(r): return {k: (np.array(r["phys_tilt"], float) if k == "tilt" else float(r[f"phys_{k}"])) for k in ("mu_s", "a0", "k", "e_wall", "e_arm", "e_floor", "mu_w", "tilt")}


def check_ball():
    """The ball alone in the full model against the recorded truth of C, 0.5 s from different start times (the arm rests)."""
    W = World(); E = []; z = np.zeros(7)
    for i, t0 in ((60, .1), (130, .3), (205, .2), (260, .4), (333, .1), (333, .8), (410, .3), (488, .2)):
        r = np.load(root / f"outputs/truth_c_dev/launch_{i:04d}.npz"); k = round(t0 / .002) - 1; W.reset(); W.start_grasp(physics(r), r["pos3"][k], r["vel3"][k], r["spin"][k])
        for _ in range(500): W.step(READY, z, z)
        p, v = W.ball_state(); q = k + 250; n = int(((r["bounces"][:, 0] > t0) & (r["bounces"][:, 0] <= t0 + .5)).sum()); E.append(1000 * np.linalg.norm(p - r["pos3"][q])); print(f"  launch {i}, from {t0} s: speed {np.linalg.norm(r['vel3'][k]):.2f} m/s, {n} bounces, difference after 0.5 s {E[-1]:.2f} mm")
    print(f"largest difference {max(E):.2f} mm")


def roll_in(W, q, speed, across, late, ph, spin=True, video=None):
    """The hand waits at joint positions q; the ball comes along the hand's x axis, `across` (m) beside the centre and `late` (s) after the planned time.  Lifted?"""
    W.reset(q); z = np.zeros(7); W.step(q, z, z); p, A = W.grip; ex, ey = A[:, 0].copy(), A[:, 1].copy(); lead = 0.3; v = speed * ex; a = ph["a0"] * (1 + ph["k"] * speed); v0 = speed + a * lead
    pos = p + ey * across - ex * (speed * (lead + late) + a * lead ** 2 / 2); pos[2] = R; vel = v0 * ex; W.start_grasp(ph, pos, vel, np.array([-vel[1], vel[0], 0]) / R)
    up, ok = FR.IK_frantik(np.vstack([np.c_[A, p + [0, 0, .12]], [0, 0, 0, 1]]), q, n_seeds=20); up = up if ok else q
    for k in range(1100):
        t = k * DT - lead; s = np.clip((t - 0.15) / 0.5, 0, 1); f = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5; W.step(q + f * (up - q), z, z, "grip" if t >= 0 else min(OPEN, R + V_FINGER * max(0.0, -t)))
        if video is not None and k % 16 == 0: video()
    return W.held()


def tolerance(speeds="0.1,0.3,0.6,1.0,1.5,2.0,2.5"):
    """late > 0: the fingers reach the ball width before the ball is at the centre of the hand (they need time to build up force).  The ball rolls past the robot (along y)."""
    W = World(); ph = dict(mu_s=.27, a0=.45, k=.05, e_wall=.8, e_arm=.7, e_floor=.6, mu_w=.2, tilt=(0.0, 0.0)); T = FR.compute_grasp_pose(np.array([.55, 0, R]), np.array([0, 1.0, 0]), R)[1]; q, ok = FR.IK_frantik(T, READY); assert ok
    for v in map(float, speeds.split(",")):
        print(f"ball {v} m/s: lifted when the ball is late by {[x for x in range(-40, 121, 10) if roll_in(W, q, v, 0.0, x / 1000, ph)]} ms", flush=True)
        for c in (0, 15, 30, 50): print(f"    {c} ms late: lifted with an error across of {[x for x in range(-20, 21, 4) if roll_in(W, q, v, x / 1000, c / 1000, ph)]} mm", flush=True)


if __name__ == "__main__": dict(ball=check_ball, tolerance=tolerance)[sys.argv[1]](*sys.argv[2:])
