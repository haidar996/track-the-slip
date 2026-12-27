"""Library of approaches with a free view (capability map with a check of self-occlusion, the idea of Hu et al. 2026, arXiv 2605.02487, for one fixed camera).  Geometry and kinematics only, calculated once, used by pilot.py (mode lean).
The camera hangs above the robot base, so only two numbers of the ball count: its distance r from the base and the direction psi of its motion relative to the direction base -> ball.  For every cell (r, psi), side of the palm (0 behind the
ball, 1 ahead of it) and turn of the gripper (0, 1): arm postures for the waiting place (NEAR metres before the ball along the inclined fingers), and for the same arm posture family the start (FAR metres before it) and the contact.
A posture is kept only if: joint limits with 0.05 rad reserve, no collision, floor 3 mm away, the network for self-collision of the planner has no objection, the camera sees all five points of the ball at the start and at the waiting place,
the way start -> waiting place takes less than 0.45 s and waiting place -> contact less than 0.35 s at full joint speed, and the hand can also stand 18 cm higher above the start.
library.py PLANNER_FOLDER OUT.npz LEAN NEAR FAR PART/PARTS       join: library.py join OUT.npz PARTS"""
import sys, os, math; sys.dont_write_bytecode = True
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import numpy as np
from pathlib import Path
RS = np.round(np.arange(0.25, 0.851, 0.05), 2); PSI = np.arange(-180, 180, 15); KEEP = 10


def lean_pose(v, side, flip, lean):
    """Hand direction: closing axis horizontal and across the motion v (unit vector), fingers inclined by lean; side +1: they point along the motion (palm behind the ball), -1: against it; flip: gripper turned by 180 degrees around the fingers."""
    z = np.array([side * math.sin(lean) * v[0], side * math.sin(lean) * v[1], -math.cos(lean)]); y = np.array([-v[1], v[0], 0.0]) * (1 if flip else -1); return np.column_stack([np.cross(y, z), y, z])


class Arm:
    """Checks of single postures: collision, floor, view."""
    def __init__(s, C, fk, m, net=None): import mujoco; s.mj, s.C, s.fk, s.m, s.d, s.net = mujoco, C, fk, m, mujoco.MjData(m), net; s.q = m.jnt_qposadr[m.joint("ball_free").id]; s.ball = m.geom("ball_geom").id; root = m.body("link0").id; s.robot = np.array([m.body_rootid[m.geom_bodyid[g]] == root for g in range(m.ngeom)]); s.body, s.off, s.rad, s.floor, s.tip = C.collision_spheres(m); s.g = np.zeros(1, np.int32)
    def put(s, q, ball=None): s.d.qpos[:7] = q; s.d.qpos[7:9] = s.C.FINGER; s.d.qpos[s.q:s.q + 7] = [*((3, 3, 1) if ball is None else ball), 1, 0, 0, 0]; s.mj.mj_kinematics(s.m, s.d)
    def free(s, q, gap=0.002):
        s.put(q)
        if (s.C.sphere_centers(s.d, s.body, s.off)[:, 2] - s.rad)[s.floor].min() < gap: return False
        s.mj.mj_collision(s.m, s.d); return not (s.d.contact.dist[:s.d.ncon] < 0).any()
    def apart(s, q, most=0.005):
        """Distance (m, at most `most`) between the lower arm links (0 to 2) and the parts from link 5 to the hand.  `free` only asks for no contact; this is the safety gap for large moves and for the lifting."""
        if not hasattr(s, "wide"):
            import copy; s.wide = copy.copy(s.m); s.wide.geom_margin[s.robot] = most; name = [s.m.body(b).name for b in s.m.geom_bodyid]; s.low = np.array([n in ("link0", "link1", "link2") for n in name]); s.high = s.robot & np.array([n not in ("link0", "link1", "link2", "link3", "link4") for n in name])
        s.put(q); s.mj.mj_collision(s.wide, s.d); g = s.d.contact.geom[:s.d.ncon]; k = s.low[g[:, 0]] & s.high[g[:, 1]] | s.high[g[:, 0]] & s.low[g[:, 1]]; return min(most, float(s.d.contact.dist[:s.d.ncon][k].min())) if k.any() else most
    def points(s, q, ball):
        """How many of the five points of the ball (centre, four at the edge) does the camera see?  The same rule as Camera.covers in pilot.py."""
        s.put(q, ball); cam, R = s.C.CAM, s.C.R_BALL; u = ball - cam; u = u / math.sqrt(u @ u); a = np.array([0.0, u[2], -u[1]]); a /= math.sqrt(a @ a); b = np.array([u[1] * a[2] - u[2] * a[1], u[2] * a[0] - u[0] * a[2], u[0] * a[1] - u[1] * a[0]]); n = 0
        for o in (np.zeros(3), a * R, -a * R, b * R, -b * R): v = ball + 0.98 * o - cam; x = s.mj.mj_ray(s.m, s.d, cam, v, None, 1, s.m.geom_bodyid[s.ball], s.g); n += not (x >= 0 and s.robot[s.g[0]] and x < 1 - R / math.sqrt(v @ v))
        return n
    def near(s, T, q0, q7s, ball=None, gap=0.002, most=1e9):
        """The posture for the hand pose T nearest to the joint angles q0, 0.05 rad away from the joint limits and without objection of the network for self-collision: (seconds at full joint speed, posture) or (None, None)."""
        lo, hi = s.C.Q_MIN + 0.05, s.C.Q_MAX - 0.05; Q = np.array([q for q7 in q7s if lo[6] < q7 < hi[6] for q in s.fk.ik(T, q7, q0)], float).reshape(-1, 7); Q = Q[np.isfinite(Q).all(1) & (Q > lo).all(1) & (Q < hi).all(1)]; Q = Q[s.net.eps_self - s.net(Q) <= 0] if s.net is not None and len(Q) else Q; w = np.max(np.abs(Q - q0) / s.C.DQ_LIM, axis=1) if len(Q) else []
        for k in np.argsort(w):
            if w[k] > most: break
            if s.free(Q[k], gap) and (ball is None or s.points(Q[k], ball) == 5): return float(w[k]), Q[k]
        return None, None


if __name__ == "__main__":
    if sys.argv[1] == "join":
        out, n = Path(sys.argv[2]), int(sys.argv[3]); A = [np.load(f"{out}.{k}.npz") for k in range(n)]; Q, N = sum(a["Q"] for a in A), sum(a["N"] for a in A); np.savez_compressed(out, Q=Q.astype(np.float32), N=N, r=RS, psi=PSI, lean=A[0]["lean"], near=A[0]["near"], far=A[0]["far"]); [Path(f"{out}.{k}.npz").unlink() for k in range(n)]
        print(f"{out.name}: {N.size} cells (distance x direction x side x turn), {int((N > 0).sum())} with an approach, {int(N.sum())} approaches"); any_ = N.max(3) > 0
        for s in (0, 1): print("palm " + ("behind" if s == 0 else "ahead ") + " the ball: # = an approach with a free view exists; rows r, columns psi = -180, -165, ... 165"); print("\n".join(f"   {RS[i]:.2f}  " + "".join("#" if x else "." for x in any_[i, :, s]) for i in range(len(RS))))
        raise SystemExit
    P, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); LEAN, NEAR, FAR = math.radians(float(sys.argv[3])), float(sys.argv[4]), float(sys.argv[5]); part, parts = (int(x) for x in sys.argv[6].split("/")); sys.path.insert(0, str(P)); os.chdir(P)
    import core as C, frantik as fk; from selfcol import SelfCollisionNet
    assert np.allclose(C.CAM[:2], 0), "the camera must hang above the base axis"; net = SelfCollisionNet("selfcol_net.npz"); arm = Arm(C, fk, C.MODEL); sel = C.PostureSelector(); shape = (len(RS), len(PSI), 2, 2); Q = np.zeros(shape + (KEEP, 3, 7)); N = np.zeros(shape, int); lo, hi = C.Q_MIN + 0.05, C.Q_MAX - 0.05; q7s = np.linspace(lo[6], hi[6], 30); delta = np.array([0.0, 0.1, -0.1, 0.25, -0.25, 0.4, -0.4])
    for n, (i, j, side, flip) in enumerate(np.ndindex(shape)):
        if n % parts != part: continue
        b = np.array([RS[i], 0.0, C.R_BALL]); a = math.radians(PSI[j]); R = lean_pose(np.array([math.cos(a), math.sin(a)]), 1 - 2 * side, bool(flip), LEAN); X = np.eye(4); X[:3, :3] = R; pose = lambda back, up=0.0: np.block([[R, (b - back * R[:, 2] + [0, 0, up])[:, None]], [np.zeros((1, 3)), 1]]); K = []
        for q7 in q7s:
            for q in fk.ik(pose(NEAR), q7, C.Q_HOME):
                q = np.asarray(q, float)
                if not (np.isfinite(q).all() and (q > lo).all() and (q < hi).all()) or not arm.free(q, 0.003) or arm.points(q, b) < 5: continue
                wf, qf = arm.near(pose(FAR), q, q[6] + delta, b, 0.003, 0.45)
                if qf is None: continue
                wc, qc = arm.near(pose(0.0), q, q[6] + delta, None, 0.002, 0.35)
                if qc is None or arm.near(pose(FAR, 0.18), qf, qf[6] + delta, None, 0.003, 0.8)[1] is None: continue
                if (net.eps_self - net(np.array([q, qf, qc])) > 0).any(): continue
                K.append((float(sel.tam(q, R[:, 2])) - 0.3 * wf, np.array([qf, q, qc])))
        kept = []
        for _, k in sorted(K, key=lambda x: -x[0]):
            if len(kept) < KEEP and all(np.max(np.abs(k[1] - o[1])) > 0.35 for o in kept): kept.append(k)
        N[i, j, side, flip] = len(kept)
        for m, k in enumerate(kept): Q[i, j, side, flip, m] = k
    np.savez(f"{OUT}.{part}.npz", Q=Q, N=N, lean=LEAN, near=NEAR, far=FAR); print(f"part {part}: {int((N > 0).sum())} cells with an approach", flush=True)
