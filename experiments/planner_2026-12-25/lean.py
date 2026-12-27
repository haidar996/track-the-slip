"""Mode lean of pilot.py: the hand comes to the ball so that ONE fixed camera above the robot base keeps seeing the ball (changes only in this adapter, not in the planner).
1. The fingers are inclined by LEAN = 45 degrees, so that the palm stands beside the view line and not in it.  2. Meeting time and arm posture come from the library of approaches with a free view (library.py): the first time at which the arm can
reach three postures one after the other for the forecast ball: start (FAR before the ball along the fingers), waiting place (NEAR), contact.  3. The hand arrives at the start with the velocity of the ball, goes to the waiting place within FALL
seconds, waits until hand and ball move together and the last picture is fresh, and only then does the last NEAR within SHUT seconds, while the planner closes the gripper.  4. If the arm hides the ball longer than 0.3 s, it goes up and aside."""
import os, math, time, numpy as np
import core as C, run_grasp as RG, frantik as fk
from library import Arm, lean_pose, RS, PSI
from guide import Guide, kin
_ = lambda k, v: float(os.environ.get(k, v))
LEAN, FAR, NEAR, FALL, SHUT = math.radians(_("LEAN", 45)), _("FAR", 0.12), _("NEAR", 0.045), _("FALL", 0.3), _("SHUT", 0.2)          # inclination; distances before the ball (m); start -> waiting place (s); waiting place -> contact (s)
VMEET, RUN, UP, FUNNEL = _("VMEET", 0.8), _("RUN", 0.3), _("UP", 0.08), _("FUNNEL", 0.10)                                                # fastest ball (m/s); run-up (s); extra heights (m): before the meeting time, beside its place
WPOS, CUT, START, LOST = _("WPOS", 3.0), _("CUT", 0.05), _("START", 0.03), _("LOST", 1.0)                                                                                                                  # factor for the place and direction of the hand in the cost of the planner (tuned for 0.06 to 0.10 m/s); shorter run-up (s) when there is no free posture for it; the approach begins when the hand is nearer than this to its start (m); new plan when the hand has not reached its start so long after the planned time (s)
SHARE, W_HIT, FLOOR_GAP, REST = _("SHARE", 0.5), _("WHIT", 300), _("GAP", 0.01), 0.03; SAFE = _("SAFE", 0.005)                                                  # share of guided samples; cost of touching the ball too early (1/m); gap to the floor (m); a ball below 0.03 m/s rests
ease = lambda s: 3 * s ** 2 - 2 * s ** 3
dease = lambda s: 6 * s * (1 - s)
unit = lambda a: np.array([math.cos(a), math.sin(a)])


class Lean:
    def __init__(s, gc, est, library):
        L = np.load(library); assert np.allclose([L["lean"], L["near"], L["far"]], [LEAN, NEAR, FAR]), "library made for other settings"; s.Q, s.N = L["Q"].astype(float), L["N"]; W = np.pad(s.N > 0, ((1, 1), (0, 0), (0, 0), (0, 0)))
        s.wide = np.any([np.roll(W, k, 1)[1 + d:len(W) - 1 + d] for d in (-1, 0, 1) for k in (-1, 0, 1)], axis=0)                      # cells with an approach, one cell wider: for a plan that is already running
        s.gc, s.est, s.tgt, s.arm = gc, est, gc.tgt, Arm(C, fk, gc.sim.m, gc.ctrl.selfcol); s.guide = gc.guide = Guide(gc.ctrl, C, SHARE); c = gc.ctrl; c.sph_eps = np.minimum(c.sph_eps, FLOOR_GAP); c._sph = (*c._sph[:3], c.sph_eps)
        gc.meet = gc.close = gc.pick = gc.clear = s.fixed = s.via = s.last = s.posture = s.go = s.old = None; s.run = RUN; gc.ctrl.l1 *= WPOS; gc.ball_at = np.zeros(3); s.dir = np.array([1.0, 0.0]); s.ready = s.spent = 0.0; s.idle = None; gc.picks, gc.clears, gc.closings, gc.clock = [], [], 0, []; s.tgt.update, s.tgt.horizon = s.look, s.horizon; s.goal = gc._goal; gc._goal = s.up; s.valid, s.path, s.start = gc._valid, gc._path, None; s.detours = 0; gc._valid, gc._path = s.safe, s.lift

    # ------------------------------------------------ geometry of the approach
    def at(s, T): return np.array(s.est.forecast(T - s.est.t), float)
    def way(s, x): v = math.hypot(x[2], x[3]); return s.fixed if s.fixed is not None else x[2:] / v if v > 0.05 else s.dir
    def pose(s, x, back, up=0.0, u=None): T = np.eye(4); T[:3, :3] = lean_pose(s.way(x) if u is None else u, *s.gc.pick, LEAN); T[:3, 3] = np.array([x[0], x[1], C.R_BALL + up]) - back * T[:3, 2]; return T
    def back(s, T):
        """Distance of the TCP from the ball along the fingers and its change per second (s.go = time at which the hand has reached the start)."""
        a = np.clip((T - s.go) / FALL, 0.0, 1.0) if s.go is not None else np.zeros(len(T)); b, db = NEAR + (FAR - NEAR) * (1 - ease(a)), -(FAR - NEAR) * dease(a) / FALL
        if s.gc.close is not None: a = np.clip((T - s.gc.close) / SHUT, 0.0, 1.0); b, db = b * (1 - ease(a)), db * (1 - ease(a)) - b * dease(a) / SHUT
        return b, db
    def ball(s, T):
        """Forecast states of the ball at the times T, and the same with the run-up: before the meeting time straight on with the velocity of the ball at the meeting time (s.run seconds; earlier: at rest)."""
        B = np.array([s.at(x) for x in T]); X = B.copy(); w = T < s.gc.meet
        if w.any(): m = s.at(s.gc.meet); X[w, :2] = m[:2] + np.outer(np.maximum(T[w] - s.gc.meet, -s.run), m[2:]); X[w, 2:] = np.outer(T[w] - s.gc.meet > -s.run, m[2:])
        return B, X
    def horizon(s, H, dt=C.T_CTRL, delay=C.T_CTRL):
        """Target path of the TCP (H+1 places); its velocities go to the cost and to the tracking controller."""
        gc = s.gc; T = gc.sim.d.time + delay + np.arange(H + 1) * dt
        if gc.meet is None: s.V = np.zeros((H + 1, 3)); s.guide.ball = None; return np.tile(gc._tcp()[0], (H + 1, 1))
        B, X = s.ball(T)
        a = s.tgt.R_g[:, 2]; b, db = s.back(T); u = np.clip((gc.meet - T) / 0.3, 0.0, 1.0); z = C.R_BALL - b * a[2] + UP * ease(u); vz = -db * a[2] - UP * dease(u) / 0.3; X[:, :2] -= np.outer(b, a[:2]); X[:, 2:] -= np.outer(db, a[:2])
        s.V = np.c_[X[:, 2:], vz]; s.guide.funnel = FUNNEL if gc.close is None else 0.0; s.guide.ball = (np.c_[B[1:, :2], np.full(H, C.R_BALL)], np.full(H, W_HIT if gc.close is None and np.linalg.norm(gc._tcp()[0][:2] - X[0, :2]) > 0.04 else 0.0)); return np.c_[X[:, :2], z]

    # ------------------------------------------------ when and how: the library
    def cell(s, y, u): r, f = math.hypot(y[0], y[1]), math.atan2(y[1], y[0]); i = int(round((r - RS[0]) / 0.05)); j = int(round((math.degrees(math.atan2(u[1], u[0]) - f) + 180) / 15)) % 24; return (i, j, f) if 0 <= i < len(RS) else None
    def chain(s, cells, side, flip, q):
        """Postures (start, waiting place, contact) of the library for the three places of the ball, one after the other without a jump (at most 0.3 s at full joint speed), the start as near as possible to the joint angles q: [(seconds, start posture), ...]."""
        A = []
        for k, (i, j, f) in enumerate(cells): a = s.Q[i, j, side, flip, :s.N[i, j, side, flip], k].copy(); a[:, 0] = (a[:, 0] + f + math.pi) % (2 * math.pi) - math.pi; A.append(a[np.abs(a[:, 0]) < C.Q_MAX[0] - 0.05])
        if min(len(a) for a in A) == 0: return []
        t = lambda a, b: np.max(np.abs(a[:, None] - b[None]) / C.DQ_LIM, axis=2); on = ((t(A[0], A[1]) < 0.3) & (t(A[1], A[2]) < 0.3).any(1)[None]).any(1); w = t(A[0], q[None])[:, 0]; return [(float(w[k]), A[0][k]) for k in np.flatnonzero(on)]
    def links(s, a, b):
        """Do the arm links keep the safety gap SAFE on the straight joint line from a to b (or at least the gap at its ends)?"""
        near = min(SAFE, s.arm.apart(a, SAFE), s.arm.apart(b, SAFE)); n = max(2, int(np.max(np.abs(b - a)) / 0.1) + 1); return all(s.arm.apart(a + (b - a) * k / n, SAFE) >= near for k in range(1, n))
    def free(s, a, b, t):
        """Is the straight joint line from a to b free (network for self-collision, floor, collision, and 3 cm away from the forecast ball), if the arm starts at the time t?"""
        n = max(2, int(np.max(np.abs(b - a)) / 0.2) + 1); P = [a + (b - a) * k / n for k in range(1, n)]; net = s.gc.ctrl.selfcol; w = 1.1 * float(np.max(np.abs(b - a) / C.DQ_LIM)) + 0.1
        if (net.eps_self - net(np.array(P)) > 0).any(): return False
        if not s.links(a, b): return False
        for k, p in enumerate(P):
            if not s.arm.free(p, FLOOR_GAP): return False
            y = s.at(t + w * (k + 1) / n); X = C.sphere_centers(s.arm.d, s.arm.body, s.arm.off)
            if (np.linalg.norm(X - [y[0], y[1], C.R_BALL], axis=1) - s.arm.rad).min() < C.R_BALL + 0.03: return False
        return True
    def choose(s, t, q):
        """The first meeting time (within 4 s) with an approach that the arm can do: dict or None."""
        a, b, n = round(FALL / 0.1), round((FALL + 0.1 + SHUT) / 0.1), 40; Y = np.array([s.at(t + 0.1 * i) for i in range(n + b + 1)]); v = np.hypot(Y[:, 2], Y[:, 3]); s.fixed = None; s.tries = 0; U = np.empty((len(Y), 2)); d = s.dir
        for i in range(len(Y)): d = U[i] = Y[i, 2:] / v[i] if v[i] > 0.05 else d
        X = [s.cell(Y[k], U[k]) for k in range(len(Y))]
        for i in range(n):
            if v[i] > VMEET: continue
            if v[i] < REST:                                                                                                                # a ball at rest can be taken from every direction
                f = math.atan2(Y[i, 1], Y[i, 0]); F = []
                for p in PSI:
                    u = unit(f + math.radians(p)); c = s.cell(Y[i], u)
                    if c is not None: F += [(w, g, side, flip, u) for side in (0, 1) for flip in (0, 1) for w, g in s.chain([c] * 3, side, flip, q)]
                return s.take(t, q, i, F)
            c = [X[i], X[i + a], X[i + b]]; r = None if None in c else s.take(t, q, i, [(w, g, side, flip, None) for side in (0, 1) for flip in (0, 1) for w, g in s.chain(c, side, flip, q) if 1.1 * w <= 0.1 * i])
            if r is not None: return r
        return None
    def take(s, t, q, i, F):
        """The nearest start posture of the list F for the meeting time t + 0.1 i with a free way from the joint angles q, directly or over a high posture; the same side and turn as in the last plan is preferred."""
        for w, g, side, flip, u in sorted(F, key=lambda x: x[0] - 0.3 * ((1 - 2 * x[2], bool(x[3])) == s.old))[:6]:
            if s.tries >= 12: return None
            s.tries += 1; via = None; ok = s.free(q, g, t)
            if not ok:
                h = C.Q_HOME.copy(); h[0] = g[0]; w = float(np.max(np.abs(h - q) / C.DQ_LIM) + np.max(np.abs(g - h) / C.DQ_LIM)); via = h; ok = (u is not None or 1.1 * w <= 0.1 * i) and s.free(q, h, t) and s.free(h, g, t + float(np.max(np.abs(h - q) / C.DQ_LIM)))
            if ok: s.old = (1 - 2 * side, bool(flip)); return dict(T=t + max(0.1 * i, 1.1 * w), pick=s.old, fixed=u, w=w, posture=g, via=via)
        return None
    def holds(s, T, more, stages=(0.0, FALL, FALL + 0.1 + SHUT)):
        """Can a plan that is already running (same side, same turn of the gripper) go on at the time T?  stages: times after T at which the library must have an approach."""
        Y = [s.at(T + a) for a in stages]
        if math.hypot(*Y[0][2:]) > VMEET + 0.1 * more: return False
        c = [s.cell(y, s.way(y)) for y in Y]; k = (0 if s.gc.pick[0] > 0 else 1, int(s.gc.pick[1])); return None not in c and all((s.wide if more else s.N)[x[0], x[1], k[0], k[1]] > 0 for x in c)

    # ------------------------------------------------ 30 times per second
    def look(s, t, q, p_ball, v_ball, a_ball=None, force=False):
        gc, tgt, good = s.gc, s.tgt, s.gc.vis.good
        if t - tgt.t_last < C.T_SELECT - 1e-9: return False
        w0 = time.perf_counter(); tgt.t_last = t; x = s.at(t); s.dir = s.way(x) if s.fixed is None else s.dir; blind = t - good[-1] if good else 0.0
        if gc.clear is None and (gc.state == "REOBSERVE" or gc.state in ("TRACK", "APPROACH") and gc.close is None and good and blind > 0.30 and (s.last is None or t > s.last + 0.15)): s.aside(t, x)          # before the meeting time the arm need not see the ball
        if gc.clear is not None:
            if len(good) - gc.clear[1] < 3 and t - gc.clear[2] > 1.0: s.aside(t, x)                                                       # still hidden after 1 s: another place
            if gc.state == "REOBSERVE" or len(good) - gc.clear[1] < 3: tgt.q_star = gc.clear[0]; s.guide.ref = None; gc.meet = gc.close = gc.pick = s.via = s.fixed = s.go = None; tgt.R_g = tgt.R_g if tgt.R_g is not None else np.diag([-1.0, 1.0, -1.0]); return True
            gc.clear = None; s.guide.force = False
        gc.meet = None
        if gc.pick is not None:
            if s.go is not None: gc.meet = s.last if gc.close is not None or s.holds(t, 1, (0.0, SHUT)) and t < s.go + FALL + 0.5 else None                                                                    # the approach goes on; the closing is never broken off
            elif t > s.due + LOST: pass                                                                                                    # the hand does not get to its start: new plan
            elif s.last > t and s.holds(s.last, 1): gc.meet = s.last                                                                     # the plan is kept as long as it is almost valid
            else: gc.meet = next((float(T) for T in np.arange(max(t, s.ready), t + 4.0, 0.1) if s.holds(T, 0)), None)                     # same approach, other time
        if gc.meet is None:
            gc.close = gc.pick = s.via = s.last = s.go = None; s.run = RUN; c = s.choose(t, q)
            if c is None: s.wait(t, q); s.spent += time.perf_counter() - w0; return False
            s.idle = None; s.guide.force = False; s.due = c["T"]
            gc.meet, gc.pick, s.fixed, s.posture, s.via, s.ready = c["T"], c["pick"], c["fixed"], c["posture"], c["via"], min(c["T"], t + 1.1 * c["w"]); s.guide.moving = True; gc.picks.append((round(float(t), 2), round(float(c["T"]), 2), *c["pick"], round(c["w"], 2), c["via"] is not None, c["fixed"] is not None))
        s.last = gc.meet; ph, vh = gc._tcp()
        if s.go is None and not s.guide.moving and t >= gc.meet - 0.02 and tgt.R_g is not None and np.linalg.norm(ph - s.pose(x, FAR)[:3, 3]) < START and np.linalg.norm(vh[:2] - x[2:]) < 0.20: s.go = t
        if gc.close is None and s.go is not None and gc.state in ("TRACK", "APPROACH") and t >= s.go + FALL and (blind < 0.12 or blind > 0.2) and np.linalg.norm(ph - s.pose(x, NEAR)[:3, 3]) < 0.012 and np.linalg.norm(vh - np.r_[x[2:], 0.0]) < 0.08: gc.close = t; gc.closings += 1
        elif gc.close is not None and gc.state != "GRASP" and t - gc.close > SHUT + 0.6: gc.close = None
        n = 3 if s.guide.moving else 1; T = t + C.T_CTRL + s.guide.gap * np.arange(n); Y = s.ball(T)[1]; b = s.back(T)[0]; far = np.linalg.norm(ph[:2] - s.pose(Y[0], b[0], 0.0, s.way(s.at(max(T[0], gc.meet))))[:2, 3]); up = np.maximum(UP * ease(np.clip((gc.meet - T) / 0.3, 0.0, 1.0)), s.guide.moving * FUNNEL * float(np.clip((far - 0.03) / 0.07, 0.0, 1.0)))
        G = [s.pose(Y[k], b[k], up[k], s.way(s.at(max(T[k], gc.meet)))) for k in range(n)]; y = Y[0]; gc.ball_at = np.r_[y[:2], C.R_BALL]; v = np.r_[y[2:], 0.0]; tgt.p_ball, tgt.v_ball, tgt.a_ball, tgt.R_g = gc.ball_at, v, None, G[0][:3, :3]; tgt.v_ref = C.reference_velocity(v, tgt.R_g)
        if s.via is not None and np.max(np.abs(s.via - q) / C.DQ_LIM) < 0.2: s.via = None
        near = s.posture if s.guide.moving else tgt.q_star; d = np.linspace(-0.3, 0.3, 9); R = []          # always the posture family of the plan: it is the one with the free view
        for k in range(n - 1, -1, -1):
            see = gc.ball_at if gc.close is None and n == 1 else None; g = next((g for more, ball in ((near[6] + d, see), (near[6] + d, None), (C.Q7_GRID[::3], None)) for g in [s.arm.near(G[k], near, more, ball, 0.002, 0.5)[1]] if g is not None), None); near = near if g is None else g; R.insert(0, near)          # never another posture family (jump of more than 0.5 s)
            if g is None and T[k] < gc.meet: s.run = max(0.0, s.run - CUT)                                                         # no free posture for the run-up: shorter
        if not s.guide.moving and gc.close is None and s.go is None and np.max(np.abs(R[0] - gc.c_cur[0]) / C.DQ_LIM) > 0.35 and s.free(gc.c_cur[0], R[0], t): s.guide.moving = True; s.posture = R[0]; R = [R[0]] * 3          # a new forecast has moved the start far away
        if s.guide.moving and s.via is None and not (s.links(gc.c_cur[0], R[0]) and s.links(gc.c_cur[0], R[1])):                         # new forecasts move the start while the arm is on its way: the arm links would come too near to each other -> over a high posture
            L = [np.r_[a, C.Q_HOME[1:]] for a in (R[0][0], 0.5 * (R[0][0] + gc.c_cur[0][0]), gc.c_cur[0][0])]; s.via = next((h for h in L if s.free(gc.c_cur[0], h, t) and s.links(h, R[0])), None); s.detours += s.via is not None
        s.guide.ref = np.array(R) if s.guide.moving and s.via is None else None; tgt.q_star = s.via if s.via is not None else R[-1]
        s.spent += time.perf_counter() - w0; return g is not None
    def wait(s, t, q):
        """No approach is possible: the arm stops, and after 0.3 s it goes back to the start posture of the planner, if the way is free."""
        if s.idle is None: h = np.clip(q + 0.1 * s.gc.c_cur[1], C.Q_MIN + 0.05, C.Q_MAX - 0.05); s.idle = t; s.tgt.q_star = h if s.arm.free(h, FLOOR_GAP) else np.array(q)
        elif t > s.idle + 0.3 and np.max(np.abs(s.tgt.q_star - C.Q_HOME)) > 1e-9 and s.free(q, C.Q_HOME, t): s.tgt.q_star = C.Q_HOME.copy()
        s.guide.ref = s.guide.ball = None; s.guide.moving = s.guide.force = True; s.tgt.R_g = s.tgt.R_g if s.tgt.R_g is not None else np.diag([-1.0, 1.0, -1.0])
    def safe(s, q):
        """The check of the planner; for the lifting (s.start set) also the safety gap SAFE between the arm links, on the real motion from s.start to q (the arm still moves with the ball when the lifting starts, so this is not a straight line)."""
        if not s.valid(q): return False
        if s.start is None: return True
        a = s.start; w = RG.duration(a, q); g = (0.0, w, np.array(a), np.array(s.gc.c_cur[1]), np.array(q)); return all(s.arm.apart(y, SAFE) >= SAFE and s.valid(y) for y in (RG.quintic(x, g)[0] for x in np.linspace(0.0, w, max(3, int(w / 0.04)))))
    def lift(s, q0, q1):
        """Directly to the end of the lifting if that motion keeps the safety gap (no random search), otherwise the path search of the planner as delivered."""
        s.start = q0
        try: ok = s.safe(q1)
        finally: s.start = None
        return [np.array(q0), np.array(q1)] if ok else s.path(q0, q1)
    def up(s, q0, p):
        """The end of the lifting: the nearest posture that the arm reaches directly and with the safety gap; if there is none, as delivered."""
        s.start = q0
        try: return s.end(q0, p)
        except RuntimeError: pass
        finally: s.start = None
        return s.end(q0, p)
    def end(s, q0, p):
        """Posture for lifting the ball to the place p.  The planner keeps the direction of the hand; if no posture exists for that, the hand turns around its closing axis (the ball stays between the fingers)."""
        try: return s.goal(q0, p)
        except RuntimeError:
            R = s.gc._hand(q0)[1]; Q = []
            for a in np.radians([15, 30, 45, 60, -15, -30]): T = np.eye(4); T[:3, :3] = R @ np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]); T[:3, 3] = p; Q += [q for q7 in C.Q7_GRID for q in fk.ik(T, q7, q0)]
            Q = np.array(Q); Q = Q[np.isfinite(Q).all(1) & (Q >= C.Q_MIN).all(1) & (Q <= C.Q_MAX).all(1)]
            for i in np.argsort(np.max(np.abs(Q - q0) / C.DQ_LIM, axis=1)):
                if np.linalg.norm(s.gc._tcp_at(Q[i]) - p) < 1e-3 and s.gc._valid(Q[i]): return Q[i]
            raise
    def aside(s, t, x):
        """The arm hides the ball: up, back and aside, to the nearest posture from which the camera would see the whole ball at its forecast place (now and 0.4 s later), until the camera has seen it three times."""
        gc = s.gc; q = gc.c_cur[0]; p, R, J = kin(np.ascontiguousarray(q, float), *s.guide.kin); T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p + [0, 0, 0.10] - 0.05 * R[:, 2]; g = s.arm.near(T, q, q[6] + np.linspace(-0.3, 0.3, 7), None, 0.002, 0.6)[1]
        B = [np.r_[s.at(t + a)[:2], C.R_BALL] for a in (0.0, 0.4)]; L = []
        for base in ([g] if g is not None else []) + [q, np.r_[q[0], C.Q_HOME[1:]]]:
            for a in (0.3, -0.3, 0.6, -0.6, 0.9, -0.9, 1.2, -1.2, 1.5, -1.5):
                h = np.array(base, float); h[0] += a
                if abs(h[0]) < C.Q_MAX[0] - 0.05: L.append((float(np.max(np.abs(h - q) / C.DQ_LIM)), h))
        L.sort(key=lambda y: y[0]); h = next((h for w, h in L if all(s.arm.points(h, b) == 5 for b in B) and s.arm.free(h)), L[-1][1]); gc.clear = (h, len(gc.vis.good), t); gc.clears.append(round(float(t), 2)); s.guide.force = True; s.guide.ball = None
    def solve(s, q0, qd0, p_tar, R_tar, v_ref, q_star):
        w0 = time.perf_counter(); out = s.guide.solve(q0, qd0, p_tar, R_tar, s.V[1:], q_star, s.V); s.gc.clock.append(time.perf_counter() - w0 + s.spent); s.spent = 0.0; return out          # computing time of the whole control step
