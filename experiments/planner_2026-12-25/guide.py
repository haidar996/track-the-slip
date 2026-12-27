"""A simple tracking controller as an extra source of samples for the MPPI (Biased-MPPI, Trevisan and Alonso-Mora 2024, arXiv 2401.09241): a part of the random samples starts from this controller, the others from the last solution as before; the cost of the planner decides.
Reason: the planner was tuned for balls of 0.06 to 0.10 m/s; its random changes of the joint accelerations are too small to correct an error of some centimetres within 0.2 s.
Near the ball: hand velocity = velocity of the target path + correction of place and direction, joint velocities by damped least squares, posture q_star in the free direction, limits of speed and acceleration as in the planner.
Far from the ball: the shortest joint move to the start posture, without sampling, as the planner does for its other large moves (a straight line of the hand would pass close to the axis of the robot, where the arm is almost stuck)."""
import math, numpy as np, numba as nb


@nb.njit(cache=True)
def mul(A, B):
    """Matrix times matrix, written out (numba needs scipy for the operator @, which this environment does not have)."""
    n, m, l = A.shape[0], B.shape[1], A.shape[1]; X = np.zeros((n, m))
    for i in range(n):
        for k in range(l):
            for j in range(m): X[i, j] += A[i, k] * B[k, j]
    return X


@nb.njit(cache=True)
def app(A, x):
    """Matrix times vector."""
    y = np.zeros(A.shape[0])
    for i in range(A.shape[0]):
        for j in range(A.shape[1]): y[i] += A[i, j] * x[j]
    return y


@nb.njit(cache=True)
def solve(A, b):
    """A x = b for a symmetric positive definite matrix (Cholesky)."""
    n = len(b); L = np.zeros((n, n)); y = np.zeros(n)
    for i in range(n):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j): s -= L[i, k] * L[j, k]
            L[i, j] = math.sqrt(s) if i == j else s / L[j, j]
    for i in range(n):
        s = b[i]
        for k in range(i): s -= L[i, k] * y[k]
        y[i] = s / L[i, i]
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, n): s -= L[k, i] * y[k]
        y[i] = s / L[i, i]
    return y


@nb.njit(cache=True)
def kin(q, pos, rot, hand_pos, hand_rot, off):
    """TCP place, hand rotation, Jacobian (6 x 7): the same chain as core.PandaFK."""
    R = np.eye(3); p = np.zeros(3); P = np.empty((7, 3)); Z = np.empty((7, 3))
    for i in range(7):
        p = p + app(R, pos[i]); A = mul(R, rot[i]); c, s = math.cos(q[i]), math.sin(q[i]); R = mul(A, np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])); P[i] = p; Z[i] = R[:, 2]
    p = p + app(R, hand_pos); H = mul(R, hand_rot); t = p + H[:, 2] * off; J = np.empty((6, 7))
    for i in range(7):
        d = t - P[i]; J[0, i] = Z[i, 1] * d[2] - Z[i, 2] * d[1]; J[1, i] = Z[i, 2] * d[0] - Z[i, 0] * d[2]; J[2, i] = Z[i, 0] * d[1] - Z[i, 1] * d[0]; J[3:, i] = Z[i]
    return t, H, J


@nb.njit(cache=True)
def turn(D):
    """Rotation vector of the rotation D."""
    c = min(1.0, max(-1.0, (D[0, 0] + D[1, 1] + D[2, 2] - 1) / 2)); a = math.acos(c); w = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]); n = math.sqrt((w ** 2).sum())
    if a < 1e-6: return np.zeros(3)
    if n < 1e-4: k = int(np.argmax(np.array([D[0, 0], D[1, 1], D[2, 2]]))); v = D[:, k].copy(); v[k] += 1.0; return a * v / math.sqrt((v ** 2).sum())
    return a * w / n


@nb.njit(cache=True)
def follow(q0, qd0, p_tar, R_tar, V, q_star, pos, rot, hand_pos, hand_rot, off, q_min, q_max, dq_lim, ddq_lim, dt, kp, kr, kn, a_max, funnel):
    """Joint accelerations (H x 7) that follow the path p_tar[0..H] with the velocities V[0..H], and the extra height at every step (H+1): as long as the hand is more than 3 cm beside its place, it stays higher (up to funnel metres from 10 cm on),
    so that it comes from above and does not push the ball."""
    H = len(p_tar) - 1; U = np.zeros((H, 7)); q, v = q0.copy(), qd0.copy(); up = np.zeros(H + 1)
    for k in range(H):
        t, R, J = kin(q, pos, rot, hand_pos, hand_rot, off); e = p_tar[k] - t; up[k] = funnel * min(1.0, max(0.0, (math.sqrt(e[0] ** 2 + e[1] ** 2) - 0.03) / 0.07)); up[k + 1] = up[k]; e[2] += up[k]; n = math.sqrt((e ** 2).sum()); w = turn(mul(R_tar, R.T)); m = math.sqrt((w ** 2).sum()); x = np.empty(6)
        x[:3] = V[min(k + 1, H)] + (e / n * min(kp * n, math.sqrt(2 * a_max * n)) if n > 1e-9 else e); x[3:] = w / m * min(kr * m, 4.0) if m > 1e-9 else w
        A = mul(J, J.T) + 1e-4 * np.eye(6); z = kn * (q_star - q); y = z + app(J.T, solve(A, x - app(J, z))); s = 1.0
        for j in range(7): y[j] = min(max(y[j], (q_min[j] + 0.02 - q[j]) / 0.1), (q_max[j] - 0.02 - q[j]) / 0.1); s = min(s, dq_lim[j] / max(1e-9, abs(y[j])))          # a joint slows down before its limit
        a = (y * s - v) / dt; r = 1.0
        for j in range(7): r = min(r, ddq_lim[j] / max(1e-9, abs(a[j])))
        U[k] = a * r; q = q + v * dt + 0.5 * U[k] * dt * dt; v = v + U[k] * dt
    return U, up


@nb.njit(cache=True)
def move(q0, qd0, ref, gap, dq_lim, ddq_lim, dt, kp, H):
    """Joint accelerations (H x 7) for the shortest move to a moving posture: ref (n x 7) = postures now, after gap seconds, after 2 gap seconds ... (straight lines between them).  All joints arrive together, the slowest one uses its limits of
    speed and acceleration; the velocity of the reference is added."""
    U = np.zeros((H, 7)); q, v = q0.copy(), qd0.copy(); n = len(ref) - 1
    for k in range(H):
        x = min(k * dt / gap, n - 1e-9); i = int(x); w = (ref[i + 1] - ref[i]) / gap; d = ref[i] + (x - i) * gap * w - q; T = 1.0 / kp
        for j in range(7): T = max(T, abs(d[j]) / min(dq_lim[j], math.sqrt(2 * 0.7 * ddq_lim[j] * abs(d[j]) + 1e-12)))
        y = d / T + w; s = 1.0; r = 1.0
        for j in range(7): s = min(s, dq_lim[j] / max(1e-9, abs(y[j])))
        a = (y * s - v) / dt
        for j in range(7): r = min(r, ddq_lim[j] / max(1e-9, abs(a[j])))
        U[k] = a * r; q = q + v * dt + 0.5 * U[k] * dt * dt; v = v + U[k] * dt
    return U


@nb.njit(cache=True)
def hit(Q, step, pos, rot, hand_pos, hand_rot, fp, fR, sb, so, cr, ball, r_ball, w, margin, margin_tip):
    """Extra cost (K x H), on every step-th state: how deep the collision spheres of the arm are in the ball with a margin (hand and arm: margin, fingers: margin_tip).  ball (H, 3): forecast places of the ball; w (H): weights at every step."""
    K, H = Q.shape[0], Q.shape[1]; out = np.zeros((K, H)); R = np.empty((10, 3, 3)); p = np.empty((10, 3)); M = np.empty((3, 3)); A = np.empty((3, 3))
    for k in range(K):
        for h in range(step - 1, H, step):
            if w[h] <= 0.0: continue
            M[:] = 0.0; M[0, 0] = M[1, 1] = M[2, 2] = 1.0; x = y = z = 0.0
            for i in range(7):
                x += M[0, 0] * pos[i, 0] + M[0, 1] * pos[i, 1] + M[0, 2] * pos[i, 2]; y += M[1, 0] * pos[i, 0] + M[1, 1] * pos[i, 1] + M[1, 2] * pos[i, 2]; z += M[2, 0] * pos[i, 0] + M[2, 1] * pos[i, 1] + M[2, 2] * pos[i, 2]; c, s = math.cos(Q[k, h, i]), math.sin(Q[k, h, i])
                for a in range(3):
                    for b in range(3): A[a, b] = M[a, 0] * rot[i, 0, b] + M[a, 1] * rot[i, 1, b] + M[a, 2] * rot[i, 2, b]
                for a in range(3): M[a, 0] = A[a, 0] * c + A[a, 1] * s; M[a, 1] = A[a, 1] * c - A[a, 0] * s; M[a, 2] = A[a, 2]
                R[i] = M; p[i, 0], p[i, 1], p[i, 2] = x, y, z
            for a in range(3):
                p[7, a] = p[6, a] + M[a, 0] * hand_pos[0] + M[a, 1] * hand_pos[1] + M[a, 2] * hand_pos[2]
                for b in range(3): R[7, a, b] = M[a, 0] * hand_rot[0, b] + M[a, 1] * hand_rot[1, b] + M[a, 2] * hand_rot[2, b]
            for f in range(2):
                for a in range(3):
                    p[8 + f, a] = p[7, a] + R[7, a, 0] * fp[f, 0] + R[7, a, 1] * fp[f, 1] + R[7, a, 2] * fp[f, 2]
                    for b in range(3): R[8 + f, a, b] = R[7, a, 0] * fR[f, 0, b] + R[7, a, 1] * fR[f, 1, b] + R[7, a, 2] * fR[f, 2, b]
            e = 0.0
            for s in range(len(sb)):
                b = sb[s]; cx = p[b, 0] + R[b, 0, 0] * so[s, 0] + R[b, 0, 1] * so[s, 1] + R[b, 0, 2] * so[s, 2]; cy = p[b, 1] + R[b, 1, 0] * so[s, 0] + R[b, 1, 1] * so[s, 1] + R[b, 1, 2] * so[s, 2]; cz = p[b, 2] + R[b, 2, 0] * so[s, 0] + R[b, 2, 1] * so[s, 1] + R[b, 2, 2] * so[s, 2]
                d = math.sqrt((cx - ball[h, 0]) ** 2 + (cy - ball[h, 1]) ** 2 + (cz - ball[h, 2]) ** 2); e += w[h] * max(0.0, cr[s] + r_ball + (margin_tip if b >= 8 else margin) - d)
            out[k, h] = e * step
    return out


class Guide:
    """solve() for an object fast_mppi.MPPI: SHARE of the samples around the tracking controller, the rest around the last solution."""
    def __init__(s, ctrl, C, share=0.5, kp=10.0, kr=8.0, kn=3.0, a_max=6.0, far=0.12): s.c, s.C, s.share, s.gain, s.far = ctrl, C, share, (kp, kr, kn, a_max), far; s.moving = True; s.force = False; s.ball = None; s.funnel = 0.0; s.ref = None; s.gap = 0.3; f = ctrl.fk; s.kin = (np.array(f.pos), np.array(f.rot), np.array(f.hand_pos, float), np.array(f.hand_rot, float), float(C.TCP_OFF)); s.used = []
    def phase(s, q0, q_star):
        """Two phases.  moving = True (set by the caller for every new plan): the large joint move along the reference s.ref (postures now, after 0.3 s, after 0.6 s), without sampling; the caller has checked that the way is free.  As soon as the arm is
        nearer to the reference than 0.12 s at full joint speed, the MPPI of the planner follows the target path, and stays with it."""
        d = float(np.max(np.abs((q_star if s.ref is None else s.ref[0]) - q0) / s.C.DQ_LIM)); s.moving = s.force or s.moving and d > s.far
    def touch(s, Q): c = s.c; k = c._kin; a = lambda x: np.ascontiguousarray(x, dtype=np.float64); return hit(Q, 3, k[0], k[1], a(k[2]), a(k[3]), k[4], k[5], c._sph[0], a(c.sph_off), a(c.sph_r), a(s.ball[0]), s.C.R_BALL, s.ball[1], 0.02, 0.004)          # s.ball = (places, weights) at every step of the horizon
    def proposal(s, q0, qd0, p_tar, R_tar, V, q_star):
        """Accelerations of the controller and the extra height of its path."""
        if not s.moving: return s.controller(q0, qd0, p_tar, R_tar, V, q_star)
        a = lambda x: np.ascontiguousarray(x, dtype=np.float64); return move(a(q0), a(qd0), a(np.tile(q_star, (2, 1)) if s.ref is None else s.ref), s.gap, s.C.DQ_LIM, s.C.DDQ_LIM, float(s.c.dt), 10.0, s.c.H), np.zeros(s.c.H + 1)
    def controller(s, q0, qd0, p_tar, R_tar, V, q_star): a = lambda x: np.ascontiguousarray(x, dtype=np.float64); return follow(a(q0), a(qd0), a(p_tar), a(R_tar), a(V), a(q_star), *s.kin, s.C.Q_MIN, s.C.Q_MAX, s.C.DQ_LIM, s.C.DDQ_LIM, float(s.c.dt), *s.gain, s.funnel)
    def solve(s, q0, qd0, p_tar, R_tar, v_ref, q_star, V):
        """The same steps as fast_mppi.MPPI.solve; V (H+1, 3) = velocity of the target path for the controller, v_ref = reference velocity of the cost."""
        c = s.c; K, H = c.K, c.H; s.phase(q0, q_star); X, up = s.proposal(q0, qd0, p_tar, R_tar, V, q_star)
        if s.moving: u = X[0]; c.U = np.vstack([X[1:], X[-1:]]); return q0 + qd0 * c.dt + 0.5 * u * c.dt ** 2, qd0 + u * c.dt
        noise = np.einsum("hk,nkj->nhj", c.interp, c.rng.normal(0.0, c.sigma, (K, c.knots, 7))); n = K - int(s.share * K); noise[0] = 0.0; U = c.U[None] + noise
        p_tar = p_tar + np.outer(up, [0, 0, 1.0]); v_ref = v_ref + np.outer(np.diff(up) / c.dt, [0, 0, 1.0])
        if n < K: noise[n] = 0.0; U[n:] = X[None] + noise[n:]
        cost, Q = c._costs(q0, qd0, U, p_tar[1:H + 1], R_tar, v_ref, q_star)
        if c.selfcol is not None: sub = slice(0, H, c.self_every); cost[:, sub] += c.w_self * np.maximum(0.0, c.selfcol.eps_self - c.selfcol(Q[:, sub].reshape(-1, 7)).reshape(K, -1))
        if s.ball is not None: cost += s.touch(Q)
        J = cost.sum(1); w = np.exp(-(J - J.min()) / c.lam); w /= w.sum(); s.used.append(float(w[n:].sum())); c.U = np.einsum("k,kht->ht", w, U); u = c.U[0]; q1, qd1 = q0 + qd0 * c.dt + 0.5 * u * c.dt ** 2, qd0 + u * c.dt; c.U = np.vstack([c.U[1:], c.U[-1:]]); c.last = {"cost_min": J.min(), "ess": 1.0 / np.sum(w ** 2)}; return q1, qd1
