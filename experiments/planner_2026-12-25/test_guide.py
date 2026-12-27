"""Checks of guide.py, library.py and lean.py against independent calculations.   ~/.venvs/mppi_planner/bin/python -B test_guide.py PLANNER_FOLDER
1. kinematics of guide.py = MuJoCo;  2. the cost of touching the ball = spheres placed by MuJoCo;  3. tracking controller: it reaches a moving target and keeps the limits;  4. joint move: time and limits;  5. the view of the library
(rays from the camera to five points of the ball) agrees with the distance between the collision spheres of the arm and the view line."""
import sys, os; sys.dont_write_bytecode = True
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = Path(sys.argv[1]).resolve(); sys.path[:0] = [str(P), str(HERE)]; os.chdir(P)
import mujoco, numba as nb, core as C, fast_mppi as FM, frantik as fk; from guide import Guide, kin, turn, move; from library import Arm; nb.set_num_threads(1)
rng = np.random.default_rng(0); m = C.MODEL; d = mujoco.MjData(m); c = FM.MPPI(seed=0); g = Guide(c, C); lo, hi = C.Q_MIN, C.Q_MAX; bad = 0; hand = m.body("hand").id; sb, so, sr, floor, tip = C.collision_spheres(m); qb = m.jnt_qposadr[m.joint("ball_free").id]
def say(name, ok, text): global bad; bad += not ok; print(f"{'ok  ' if ok else 'BAD '} {name}: {text}", flush=True)
# 1 kinematics
e = np.zeros(3)
for _ in range(200):
    q = rng.uniform(lo, hi); d.qpos[:7] = q; d.qpos[7:9] = C.FINGER; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); p, R, J = kin(q, *g.kin); H = d.xmat[hand].reshape(3, 3); x = d.xpos[hand] + C.TCP_OFF * H[:, 2]; jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, jr, x, hand); e = np.maximum(e, [np.abs(p - x).max(), np.abs(R - H).max(), np.abs(J - np.r_[jp[:, :7], jr[:, :7]]).max()])
say("kinematics against MuJoCo, 200 postures", e.max() < 1e-9, "largest difference place %.1e m, rotation %.1e, Jacobian %.1e" % tuple(e))
# 2 cost of touching the ball
K, H = 40, 30; Q = np.empty((K, H, 7)); B = np.empty((H, 3)); W = rng.uniform(100, 400, H); W[rng.integers(0, H, 5)] = 0.0
for h in range(H): B[h] = [rng.uniform(0.3, 0.6), rng.uniform(-0.3, 0.3), C.R_BALL]
for k in range(K):
    for h in range(H):
        T = np.eye(4); T[:3, :3] = np.diag([1.0, -1.0, -1.0]); T[:3, 3] = B[h] + rng.uniform(-0.06, 0.06, 3) + [0, 0, 0.05]; S = [q for q in fk.ik(T, rng.uniform(lo[6], hi[6]), C.Q_HOME) if np.isfinite(q).all()]; Q[k, h] = S[rng.integers(len(S))] if S else rng.uniform(lo, hi)
g.ball = (B, W); A = g.touch(Q); X = np.zeros((K, H))
for k in range(K):
    for h in range(2, H, 3):
        d.qpos[:7] = Q[k, h]; d.qpos[7:9] = C.FINGER; mujoco.mj_kinematics(m, d); x = C.sphere_centers(d, sb, so); fingers = np.array([m.body(int(b)).name.endswith("finger") for b in sb]); X[k, h] = 3 * W[h] * np.maximum(0.0, sr + C.R_BALL + np.where(fingers, 0.004, 0.02) - np.linalg.norm(x - B[h], axis=1)).sum()
say("cost of touching the ball against MuJoCo", np.abs(A - X).max() < 1e-6 * max(1.0, X.max()) and (X > 0).sum() > 50, f"{(X > 0).sum()} of {X[:, 2::3].size} states touch, largest cost {X.max():.0f}, largest difference {np.abs(A - X).max():.1e}")
# 3 tracking controller
q = C.Q_HOME.copy(); qd = np.zeros(7); p0, R0, _ = kin(q, *g.kin); v = np.array([0.0, 0.3, 0.0]); dt = float(c.dt); top = np.zeros(2)
for k in range(60):
    T = np.arange(c.H + 1) * dt + k * dt; path = p0 + [0.05, -0.05, -0.05] + T[:, None] * v; U = g.controller(q, qd, path, R0, np.tile(v, (c.H + 1, 1)), C.Q_HOME)[0]; u = U[0]; q = q + qd * dt + 0.5 * u * dt ** 2; qd = qd + u * dt; top = np.maximum(top, [np.max(np.abs(qd) / C.DQ_LIM), np.max(np.abs(u) / C.DDQ_LIM)])
p, R, J = kin(q, *g.kin); e = np.linalg.norm(p - (p0 + [0.05, -0.05, -0.05] + 60 * dt * v)); a = np.degrees(np.linalg.norm(turn(R0 @ R.T))); say("tracking controller, target with 0.3 m/s, after 1.2 s", e < 0.005 and a < 1.5 and top.max() < 1 + 1e-9, f"error {1000 * e:.1f} mm, {a:.1f} degrees, largest speed {top[0]:.2f} and acceleration {top[1]:.2f} of the limits")
# 4 joint move
late, top = [], np.zeros(2)
for _ in range(200):
    q, goal, qd = rng.uniform(lo, hi), rng.uniform(lo, hi), np.zeros(7); w = np.max(np.abs(goal - q) / C.DQ_LIM); n = 0
    while np.max(np.abs(goal - q) / C.DQ_LIM) > 0.02 and n < 400: u = move(q, qd, np.tile(goal, (2, 1)), 0.3, C.DQ_LIM, C.DDQ_LIM, dt, 10.0, 1)[0]; q = q + qd * dt + 0.5 * u * dt ** 2; qd = qd + u * dt; n += 1; top = np.maximum(top, [np.max(np.abs(qd) / C.DQ_LIM), np.max(np.abs(u) / C.DDQ_LIM)])
    late.append(n * dt - w)
say("joint move, 200 random moves", max(late) < 0.45 and top.max() < 1 + 1e-9, f"shortest time + {np.median(late):.2f} s (largest + {max(late):.2f}), largest speed {top[0]:.2f} and acceleration {top[1]:.2f} of the limits")
# 5 view
arm = Arm(C, fk, m); same = n = 0
for _ in range(300):
    b = np.array([rng.uniform(0.25, 0.8), rng.uniform(-0.4, 0.4), C.R_BALL]); q = rng.uniform(lo, hi); s5 = arm.points(q, b); arm.put(q, b); x = C.sphere_centers(arm.d, sb, so); u = b - C.CAM; L = np.linalg.norm(u); w = np.clip((x - C.CAM) @ u / L ** 2, 0, 1); gap = (np.linalg.norm(x - C.CAM - w[:, None] * u, axis=1) - sr).min()
    if gap > C.R_BALL + 0.005: n += 1; same += s5 == 5
    if gap < -0.02: n += 1; same += s5 < 5
say("view: spheres far from the view cone = ball visible, spheres deep in the view line = ball not fully visible", same == n and n > 100, f"{same} of {n} clear cases agree")
print("ALL OK" if not bad else f"{bad} BAD"); sys.exit(bad > 0)
