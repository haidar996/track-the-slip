"""Can an inclined hand keep the ball visible for the camera above the base?  Geometry and kinematics only: no launch, no filter, no planner run.
The camera hangs above the robot base, so everything is symmetric around the vertical axis: only the distance r of the ball and the direction psi of its motion (0 = away from the base, 90 = sideways, 180 = towards the base) count.
Hand: closing axis horizontal and across the motion (as in the planner).  The hand is turned around this axis by the angle tilt:  tilt > 0: the fingers point forward (palm behind the ball), tilt < 0: the fingers point backward (palm ahead of the ball).
back = distance of the TCP from the ball centre along the fingers.  Visible = five rays from the camera (centre and four edge points) reach the ball, the same rule as in pilot.py.
incline.py PLANNER_FOLDER"""
import os, sys, math; sys.dont_write_bytecode = True
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
from pathlib import Path
P = Path(sys.argv[1]); sys.argv = sys.argv[:1]; sys.path.insert(0, str(P)); os.chdir(P)
import numpy as np, mujoco, core as C, frantik as fk
m = C.MODEL; d = mujoco.MjData(m); BQ = m.jnt_qposadr[m.joint("ball_free").id]; BALL = m.geom_bodyid[m.geom("ball_geom").id]; root = m.body("link0").id; ROBOT = np.array([m.body_rootid[m.geom_bodyid[g]] == root for g in range(m.ngeom)]); body, off, rad, ground, tip = C.collision_spheres(); MARGIN = np.where(tip, C.EPS_ENV_TIP, C.EPS_ENV)
sel = C.PostureSelector(); FLOOR = m.geom("floor").id
def pose(p, psi, tilt, back):
    v = np.array([math.cos(psi), math.sin(psi), 0.0]); R = C.grasp_orientation(v); a = -tilt; Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]); T = np.eye(4); T[:3, :3] = R @ Ry; T[:3, 3] = p - back * T[:3, 2]; return T
def visible(ball):
    u = ball - C.CAM; u /= np.linalg.norm(u); a = np.cross(u, [1.0, 0, 0]); a /= np.linalg.norm(a); b = np.cross(u, a); g = np.zeros(1, np.int32); n = 0
    for o in (np.zeros(3), a * C.R_BALL, -a * C.R_BALL, b * C.R_BALL, -b * C.R_BALL): v = ball + 0.98 * o - C.CAM; x = mujoco.mj_ray(m, d, C.CAM, v, None, 1, BALL, g); n += not (x >= 0 and ROBOT[g[0]] and x < 1 - C.R_BALL / np.linalg.norm(v))
    return n
def postures(T, ball):
    """All reachable postures without collision and with the ground margin of the planner: (visible points 0 to 5, quality TAM)."""
    out = []
    for flip in (np.eye(3), np.diag([-1.0, -1.0, 1.0])):                                                              # the gripper is symmetric
        X = T.copy(); X[:3, :3] = T[:3, :3] @ flip
        for q7 in C.Q7_GRID[::3]:
            for q in fk.ik(X, q7, C.Q_HOME):
                q = np.asarray(q, float)
                if not C.PostureSelector._valid(q): continue
                d.qpos[:7] = q; d.qpos[7:9] = C.FINGER; d.qpos[BQ:BQ + 7] = [*ball, 1, 0, 0, 0]; mujoco.mj_kinematics(m, d); z = C.sphere_centers(d, body, off)[:, 2] - rad - MARGIN
                if (z[ground] < 0).any(): continue
                mujoco.mj_collision(m, d)
                if any(c.dist < 0 and sel.ball_geom not in (c.geom1, c.geom2) for c in d.contact[:d.ncon]): continue
                out.append((visible(ball), sel.tam(q, X[:3, 2]), q))
    return out
if __name__ == "__main__":
    RS, PS = (0.35, 0.45, 0.55, 0.65), (0, 45, 90, 135, 180)
    for back in (0.0, 0.04):
        print(f"\nTCP {100 * back:.0f} cm before the ball.  Table: best number of visible points of 5 over all postures (- = the arm cannot do it); 5 = the camera sees the whole ball"); print("tilt      " + "   ".join(f"r {r:.2f}: " + " ".join(f"{p:>3d}" for p in PS) for r in RS))
        for tilt in (0, 20, 35, 50, 60, 70, -20, -35, -50, -60, -70):
            row = []
            for r in RS:
                c = []
                for p in PS: b = np.array([r, 0.0, C.R_BALL]); o = postures(pose(b, math.radians(p), math.radians(tilt), back), b); c.append(f"{max(x[0] for x in o):>3d}" if o else "  -")
                row.append("        " + " ".join(c))
            print(f"{tilt:>4d}  " + "   ".join(row), flush=True)
