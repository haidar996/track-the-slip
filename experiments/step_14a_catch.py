#!/usr/bin/env python3
"""Step 7: closed-loop catch test with the Franka arm on simulator C.  The robot must grasp and lift the rolling ball.

Ball      a recorded launch of C with its camera detections (condition --cond).  When the hand comes near, the ball goes on in the full model (catch_world.py):
          contacts of C, fingers, palm.
Camera    a detection is lost when the moving arm covers the ball: rays from the camera to the centre and four edge points of the ball.
Estimator any method of the paper, learned on B.  It gets every picture when it ARRIVES and says where the ball will be.
Planner   the functions of the teammate (dynamic_grasping, shared): hand along the ball velocity, frantik IK, quintic motions, workspace check, correction time
          0.06 s, scan of the catch time in steps of 0.1 s.  Their scan assumes a straight constant-velocity ball; here the position at the catch time comes from
          the estimator.  The earliest reachable catch time is taken.  Every new picture then moves the target for the SAME catch time; when the target can no
          longer be reached, the planner searches again.  A plan must keep the joint speed and torque limits; it starts 20 ms after the picture arrives.
Grasp     12 cm above the meeting point, then down; last correction 0.1 s before the catch.  The fingers close so that they reach the ball width when the
          estimator says that the ball passes the hand (teammate's rule), 30 ms early because the force needs time; then full force, then up again.
Result    lifted = the ball is in the air between both fingers.  One attempt per launch.
Launches  the 500 development launches of C: no method that learned on B has seen them.  Often the ball rests before the arm arrives; that is easy for every
          method.  So the test uses the launches in which perfect knowledge ("true") lifts a ball that still moves at the catch time (at least 0.1 m/s).
Measure   share of these launches in which the ball is lifted out of its motion.  No attempt, or waiting until the ball rests, counts as not caught.
          Rule fixed on 2026-12-24 before any method was compared.
Noise     "roll+mu~1" = the same method, the camera noise is drawn again (seed + 20000).  The test averages three draws per launch (step_14b_catch_table.runs).
Usage: python3 experiments/step_14a_catch.py --methods true --cond all_real [--part 0/2] ; then --methods cv,roll+mu,imm+mu,knet,slip+mu --cond all_real
Output: outputs/step7/true_<cond>.*.json, outputs/step7/<train>_<cond>_<method>.*.json"""
import argparse, json, math, sys, time
from pathlib import Path
from statistics import NormalDist
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments"), str(root.parent)]
ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
import catch_world as W
from catch_world import DT, READY, V_FINGER
from shared import franka_common as FR
import step_10b_learn as L, slipkf as K, immkf as I
from step_15a_make_final import noise_seed

# planner settings: reserve = largest load of a new plan (share of the joint limits); patience = failed updates before a new search; home = seconds without a plan
# before the arm goes home; freeze = last correction before the catch (s); late = how long the hand waits for a late ball (s);
# lead = the fingers reach the ball width this long before the ball is at the centre of the hand (s): the force needs time to build up (catch_world.py tolerance)
SET = dict(reserve=1.0, patience=15, home=0.3, freeze=0.10, late=0.2, lead=0.03)
PLAN, CORR, LOOK = 0.02, 0.06, 4.0                                           # planning time, correction time (teammate), how far ahead the planner looks (s)
R_BALL, BOX, OUT = 0.03, (-0.041, 0.0, 0.143, 0.125), root / "outputs" / "step7"
V_MIN = 0.1                                                                  # a ball slower than this (m/s) counts as resting
NAME = "dev"                                                                 # set of launches: dev, final, or a rehearsal of step_15a_make_final.py
TAG = ""                                                                     # own result files for a check with other planner settings (--tag with --set)


class Truth:
    """Perfect knowledge of the future (upper bound)."""
    def __init__(self, raw): self.r, self.t, self.ready = raw, None, False
    def update(self, t, xy, valid): self.t = t; self.ready = self.ready or bool(valid)
    def forecast(self, dt): r, T = self.r, self.t + dt; return tuple(float(np.interp(T, r["t_phys"], r[k][:, j])) for k in ("pos", "vel") for j in (0, 1))


class Synthetic(Truth):
    """Neutral estimator, only for choosing the planner settings: the true future plus a random error.  Its size is the mean of the real filters roll+mu, slip+mu and
    imm+mu (learned on B, all_real, development-test launches of C), not the error of one of them.  What the real filters show, and this one repeats:
      - about 4 mm for a ball at rest, whatever the forecast time; in motion 16 % + 13 % per second of forecast time (RMS) of the path from the last picture to the target;
      - some launches are easy and some are hard (the median error is half of the RMS): every launch has its own size, spread evenly over the launches;
      - twice as large along the path as across; the error of the forecast for a fixed time changes within 0.1 to 0.3 s, but only when new pictures arrive.
    scale ("synthetic@0.5"): the same errors, but smaller or larger, for the curve of the catches against the forecast error."""
    def __init__(self, raw, i, scale=1.0):
        super().__init__(raw); g = np.random.default_rng([99, i]); self.size = scale * math.exp(0.6 * NormalDist().inv_cdf(0.02 + 0.96 * (0.6180339887 * i % 1.0)) - 0.18); self.seen = 0.0; self.u = []; v = np.hypot(raw["vel"][:, 0], raw["vel"][:, 1])
        self.path = np.r_[0.0, np.cumsum(np.hypot(np.diff(raw["pos"][:, 0]), np.diff(raw["pos"][:, 1])))]; last = np.maximum.accumulate(np.where(v > 0.02, np.arange(len(v)), 0)); self.rest = float(raw["t_phys"][last[-1]]); self.way = (raw["vel"][:, :2] / np.maximum(v, 1e-9)[:, None])[last]          # direction of the motion, at rest the last one
        for tau in (0.1, 0.3):
            c, u, U = math.exp(-1 / 60 / tau), g.normal(size=2), []
            for _ in range(700): u = c * u + math.sqrt(1 - c * c) * g.normal(size=2); U.append(u)
            self.u.append(np.array(U))
    def update(self, t, xy, valid): super().update(t, xy, valid); self.seen = t if valid else self.seen
    def forecast(self, dt):
        x = super().forecast(dt); k = min(699, int(self.seen * 60 + 0.5)); T = self.t + dt; tp = self.r["t_phys"]; way = max(0.0, float(np.interp(T, tp, self.path) - np.interp(self.seen, tp, self.path))); d = self.way[min(len(tp) - 1, int(np.searchsorted(tp, T)))]
        a, b = self.size * (0.003 * self.u[0][k] + way * (0.16 + 0.13 * max(0.0, min(T, self.rest) - self.seen)) * np.array([0.76, 0.34]) * self.u[1][k]); return x[0] + a * d[0] - b * d[1], x[1] + a * d[1] + b * d[0], x[2], x[3]


class Scaled(Truth):
    """A real method with smaller or larger errors: truth + scale * (its forecast - truth), e.g. "roll+mu@0.5".  For the curve of the catches against the error."""
    def __init__(self, raw, est, scale): super().__init__(raw); self.est, self.scale = est, scale
    def update(self, t, xy, valid): self.est.update(t, xy, valid); self.t, self.ready = self.est.t, self.est.ready
    def forecast(self, dt): return tuple(x + self.scale * (y - x) for x, y in zip(super().forecast(dt), self.est.forecast(dt)))


class ConstantVelocity:
    """The cv filter of immkf_core.cpp in plain numpy (checked against it in step_11b_check_opponents.py)."""
    def __init__(self, sigma, q): self.R, self.q = sigma ** 2, q; self.reset()
    def reset(self): self.t = self.x = self.first = self.old = None; self.ready = False
    def update(self, t, xy, valid):
        z = np.array(xy, float) if valid else None
        if z is not None and self.old is not None and (z == self.old).all(): z = None
        if z is not None: self.old = z
        if self.x is None:
            if z is not None and self.first is None: self.first = (t, z)
            elif z is not None: h = t - self.first[0]; self.x = np.r_[z, (z - self.first[1]) / h]; self.P = np.kron([[self.R, self.R / h], [self.R / h, 2 * self.R / h ** 2 + .0025]], np.eye(2))
        else:
            h = t - self.t; F = np.kron([[1, h], [0, 1]], np.eye(2)); self.x = F @ self.x; self.P = F @ self.P @ F.T + self.q * np.kron([[h ** 3 / 3, h * h / 2], [h * h / 2, h]], np.eye(2))
            if z is not None: G = self.P[:, :2] @ np.linalg.inv(self.P[:2, :2] + self.R * np.eye(2)); self.x = self.x + G @ (z - self.x[:2]); self.P = self.P - G @ self.P[:2]
        self.t = t; self.ready = self.x is not None and t - self.first[0] >= 0.1
    def forecast(self, dt): return (*(self.x[:2] + dt * self.x[2:]), *self.x[2:])


def estimator(method, train, cond, raw, i=0):
    if method == "true": return Truth(raw)
    if method.startswith("synthetic"): return Synthetic(raw, i, float((method.split("@") + ["1"])[1]))
    if "@" in method: return Scaled(raw, estimator(method.split("@")[0], train, cond, raw, i), float(method.split("@")[1]))
    from step_10d_transfer import pick
    if method in L.FILTERS: return K.SlipKF(pick(train, cond, method)["numbers"], L.FILTERS[method][0])
    if method == "cv": q = pick(train, cond, "cv")["numbers"]; return ConstantVelocity(q["sigma"], q["q"])
    if method.startswith("imm"): return I.IMMKF(pick(train, cond, method)["numbers"])
    import step_11e_evaluate_all as EV, torch                                 # networks: "name#1" = seed 1
    m, k = (method.split("#") + ["0"])[:2]; p = EV.files(train, cond, m)[int(k)]
    if m == "gru": return EV.G.GRUForecaster(torch.load(p, weights_only=False))
    if m.startswith("knet"):
        import knet_cpp; e = EV.knet.KNet(p, *EV.knet_law(train, cond, m, int(k))[:2], 1.22, BOX); e.forecast = lambda dt: knet_cpp.forecast(e.s, dt, e.c, e.E, e.L, e.obs); return e      # same forecast as KNet's own, in C++ (the planner asks thousands of times)
    if m.startswith("res"): return EV.R.Online(p, L.CONDITIONS[cond].delay)
    raise ValueError(method)


class Quintic:
    """Joint motion from the state (q, v, a) at t0 to rest in q1 at t1."""
    def __init__(self, t0, q, v, a, t1, q1):
        T = max(t1 - t0, 1e-3); d = q1 - q; self.t0, self.t1, self.q1 = t0, t0 + T, q1
        self.c = np.array([(12 * d - 6 * v * T - a * T * T) / (2 * T ** 5), (-30 * d + 16 * v * T + 3 * a * T * T) / (2 * T ** 4), (20 * d - 12 * v * T - 3 * a * T * T) / (2 * T ** 3), a / 2, v, q])
    def __call__(self, t):
        if t >= self.t1: return self.q1, np.zeros(7), np.zeros(7)
        s = t - self.t0; c = self.c; return ((((c[0] * s + c[1]) * s + c[2]) * s + c[3]) * s + c[4]) * s + c[5], (((5 * c[0] * s + 4 * c[1]) * s + 3 * c[2]) * s + 2 * c[3]) * s + c[4], ((20 * c[0] * s + 12 * c[1]) * s + 6 * c[2]) * s + 2 * c[3]
    def load(self, arm):
        """Largest share of the joint speed and torque limits along the motion (torques with 5 % reserve for the feedback)."""
        P = [self(self.t0 + f * (self.t1 - self.t0)) for f in np.linspace(0, 0.98, 22)]; x = max(float(np.max(np.abs(v) / FR.DQ_MAX)) for _, v, _ in P)
        return x if x > 1 else max(x, *(float(np.max(np.abs(arm.torque(*p)) / FR.TAU_MAX)) / 0.95 for p in P[::2]))


def goal(p, v, seed, seed_b=None, n=42, late=None):
    """Joint positions 12 cm above and at the grasp (teammate's poses and IK); None when not reachable.  seed_b: positions of the running plan at the grasp.
    late(a): True when the arm cannot be at a in time (a quick test before the second, equally slow IK); the answer is then False."""
    Tp, Tg = FR.compute_grasp_pose(np.array([p[0], p[1], R_BALL]), np.array([v[0], v[1], 0.0]), R_BALL)
    if not (FR.check_workspace(Tp[:3, 3]) and FR.check_workspace(Tg[:3, 3])): return None
    a, ok = FR.IK_frantik(Tp, seed, n_seeds=n)
    if not ok: return None
    if late is not None and late(a): return False
    b, ok = FR.IK_frantik(Tg, a if seed_b is None else seed_b, n_seeds=n); return (a, b) if ok else None


def direction(x, old=None):
    """Gripper direction for the forecast x = (x, y, vx, vy): along the ball velocity (teammate); for a ball at rest away from the robot base.  The gripper is
    symmetric, so the sign is free: outward from the base, or as in the running plan."""
    h = np.array(x[2:] if math.hypot(x[2], x[3]) > 0.05 else x[:2]) if old is None or math.hypot(x[2], x[3]) > 0.05 else old; return h if h @ (np.array(x[:2]) if old is None else old) >= 0 else -h


def descent(arm, a, b):
    """Shortest time to go from joint positions a to b (rest to rest) with 10 % reserve for later corrections."""
    z = np.zeros(7); return next((T for T in (0.3, 0.35, 0.4, 0.5, 0.6, 0.8) if Quintic(0.0, a, z, z, T, b).load(arm) <= 0.9), None)


def passing(at, hand, tc, ex):
    """Time at which the ball passes the hand (axis ex) according to the forecast at(time); hand(time) = position of the hand on its plan.  Not before the hand is
    down (8 mm above its lowest point); a late ball is awaited for SET["late"] seconds."""
    x = at(tc)
    if math.hypot(x[2], x[3]) < 0.05: return tc
    T = np.arange(tc - 0.1, tc + SET["late"] + 1e-9, 0.01); H = np.array([hand(t) for t in T]); ok = H[:, 2] < H[-1, 2] + 0.008; T, H = T[ok], H[ok]
    s = np.array([(np.array(at(t)[:2]) - h[:2]) @ ex for t, h in zip(T, H)]); i = np.flatnonzero(s[:-1] * s[1:] <= 0); return float(T[i[0]] + 0.01 * s[i[0]] / (s[i[0]] - s[i[0] + 1])) if len(i) and s[i[0]] != s[i[0] + 1] else float(T[np.abs(s).argmin()])


def trial(arm, est, rec, raw, t_end=9.0, each=None):
    """One launch, one attempt.  Returns what happened."""
    np.random.seed(0); arm.reset(); z = np.zeros(7); ref = Quintic(0.0, READY, z, z, 0.0, READY); tc = tb = grip = None; heading = None; k = kc = 0; seen = {}; pending = []; n_search = n_update = lost = 0; no_way = set(); first_tc = None; fails = 0; idle = None; frames, arrive = rec["t_capture"], rec["t_arrival"]; full = False; up = None
    true = lambda t: tuple(float(np.interp(t, raw["t_phys"], raw[n][:, j])) for n in ("pos", "vel") for j in (0, 1))
    for i in range(int(t_end / DT)):
        t = i * DT
        if up is None:
            while kc < len(frames) and frames[kc] <= t: P = np.array([*true(frames[kc])[:2], R_BALL]); seen[kc] = not arm.covers(P); lost += bool(rec["valid"][kc]) and not seen[kc]; kc += 1           # the picture is taken now
            while pending and t >= pending[0][0]: ref = pending.pop(0)[1]                          # a plan starts after its planning time; later plans wait in line
            while k < len(arrive) and arrive[k] <= t and k < kc:                                   # a picture arrives
                est.update(float(frames[k]), rec["xy"][k], bool(rec["valid"][k]) and seen[k]); k += 1; at = lambda T: est.forecast(T - est.t)
                if not est.ready or (tc is None and k % 2): continue                               # without a plan it searches at every second picture
                if tc is not None and t > tc - 0.25: plan_now = pending[-1][1] if pending else ref; grip = passing(at, lambda T: FR.ee_position(FR.ik_model, FR.ik_data, FR.ik_ee_id, plan_now(T)[0]), tc, heading / np.linalg.norm(heading)) - SET["lead"]
                if tc is not None and t > tc - SET["freeze"]: continue
                t0 = t + PLAN; q0, v0, a0 = (pending[-1][1] if pending else ref)(t0)
                if tc is not None:                                                                 # move the target of the running plan
                    x = at(tc); down = t0 >= tb; heading = heading if down else direction(x, heading); g = goal(x[:2], heading, plan[0], plan[1], 1); done = False       # stay near the joint positions of the plan
                    if g is not None:
                        for f in (1.0, 0.75, 0.5, 0.25):                                           # as far as the joint limits allow
                            a, b = (plan[j] + f * (g[j] - plan[j]) for j in (0, 1)); r = Quintic(t0, q0, v0, a0, tc if down else tb, b if down else a)
                            if r.load(arm) <= 1.0 and (down or Quintic(0.0, a, z, z, tc - tb, b).load(arm) <= 1.0): plan = (a, b); target = target + f * (np.array(x[:2]) - target); pending.append((t0, r)); n_update += 1; done = f > 0.5; break
                    fails = 0 if done else fails + 1
                    if fails < SET["patience"] or down or tb - t0 < 0.15: continue
                    tc = grip = None; idle = t; fails = 0                                          # the target has moved too far: search again
                for T in np.arange(math.ceil((t0 + 0.4) * 10) / 10, min(t0 + LOOK, t_end - 1.0), 0.1):  # earliest reachable catch time
                    x = at(T)
                    if math.hypot(x[0], x[1]) > 0.86 or math.hypot(x[0], x[1]) < 0.1: continue
                    h = direction(x); key = (round(200 * x[0]), round(200 * x[1]), round(10 * math.atan2(h[1], h[0]))); g = None if key in no_way else goal(x[:2], h, q0, late=lambda a: T - 0.3 - t0 < FR.quintic_min_time(q0, a) + CORR)      # 0.3 s = fastest way down
                    if g is None: no_way.add(key)
                    if not g: continue
                    T2 = descent(arm, *g)
                    if T2 is None or T - T2 - t0 < FR.quintic_min_time(q0, g[0]) + CORR: continue
                    r = Quintic(t0, q0, v0, a0, T - T2, g[0])
                    if r.load(arm) > SET["reserve"] or min(FR.ee_position(FR.ik_model, FR.ik_data, FR.ik_ee_id, r(t0 + f * (r.t1 - t0))[0])[2] for f in (0.3, 0.5, 0.7, 0.85)) < 0.1: continue      # not through the floor
                    tc, tb, plan, heading, target = float(T), float(T - T2), g, h, np.array(x[:2]); grip = tc - SET["lead"]; pending.append((t0, r)); n_search += 1; first_tc = first_tc or tc; break
            if tc is None and idle is not None and t - idle > SET["home"] and not pending: q, v, a = ref(t); ref = Quintic(t, q, v, a, t + max(0.8, 1.3 * FR.quintic_min_time(q, READY)), READY); idle = None      # no plan: go home, the hand must not hide the ball
            if tc is not None and not pending and t >= tb and ref.t1 <= tb + 1e-6: q, v, a = ref(t); ref = Quintic(t, q, v, a, tc, plan[1])        # start going down
            if tc is not None and not full and i % 2 == 0 and i and t > tb:                        # the ball can now be touched: go on in the full model
                x = true(t); e = arm.grip[0]
                if t >= grip - 0.03 or (e[2] < 0.085 and math.hypot(x[0] - e[0], x[1] - e[1]) < 0.15): n = i // 2 - 1; arm.start_grasp(W.physics(raw), raw["pos3"][n], raw["vel3"][n], raw["spin"][n]); full = True
            if full and t >= grip:                                                                 # the fingers have reached the ball width: full force, then up
                (p, _), (e, A), x = arm.ball_state(), arm.grip, true(t); d = (p - e)[:2]; info = dict(t_catch=t, first_t_catch=first_tc, distance_mm=1000 * float(np.linalg.norm(d)), along_mm=1000 * float(d @ A[:2, 0]), across_mm=1000 * float(d @ A[:2, 1]), ball_speed=math.hypot(x[2], x[3]),
                    arm_error_mm=1000 * float(np.linalg.norm(e[:2] - FR.ee_position(FR.ik_model, FR.ik_data, FR.ik_ee_id, plan[1])[:2])), touched_before_ms=None if arm.touch is None else 1000 * float(arm.d.time - arm.touch)); up = t + 0.15; end = up + 0.55; hold = ref
        if up is None: finger = None if tc is None or grip is None else min(W.OPEN, R_BALL + V_FINGER * max(0.0, grip - t))
        else:
            finger = "grip"
            if t >= up and hold is ref: q, v, a = ref(t); ref = Quintic(t, q, v, a, up + 0.5, plan[0])
            if t >= end or (t >= up and arm.d.qpos[7] < 0.02): return dict(attempt=True, lifted=arm.held(), **info, searches=n_search, updates=n_update, lost_pictures=int(lost))        # closed fingers: missed
        if n_search: arm.step(*ref(t), finger)                                                     # before the first plan the arm rests
        if each is not None: each(t, arm, est, full, tc)
    return dict(attempt=False, lifted=False, searches=n_search, updates=n_update, lost_pictures=int(lost))


def launch(i, cond, draw=0):
    """Recorded launch i of C.  Pictures in which the RESTING arm of the recording hid the ball get the computed detection; the moving arm decides in the trial."""
    from step_9f_make_d_records import detect, shift
    f = np.load(root / "outputs" / f"raw_60hz_c_{NAME}" / f"launch_{i:04d}.npz"); raw = {k: f[k] for k in f.files}; hid = np.flatnonzero(np.isnan(raw["uvz"][:, 0])); at = np.c_[raw["true_xy"], np.interp(raw["frame_t"], raw["t_phys"], raw["pos_z"])]
    if len(hid): raw["uvz"] = raw["uvz"].copy(); raw["uvz"][hid] = np.array([detect(p) for p in at[hid]]) + np.c_[shift(at[:, :2], i)[hid], np.zeros(len(hid))]
    t = np.load(root / "outputs" / f"truth_c_{NAME}" / f"launch_{i:04d}.npz"); raw.update(pos3=t["pos3"], vel3=t["vel3"])                    # full truth (height, vertical speed) for the grasp
    return raw, L.apply_condition(L.CAM, raw, L.CONDITIONS[cond], (1000 if NAME == "dev" else noise_seed(NAME, "C")) + 20000 * draw + i)


def path(name): return OUT / (("" if NAME == "dev" else f"{NAME}_") + (f"{TAG}_" if TAG else "") + name)


def results(name): return sorted((r for p in OUT.glob(f"{path(name).name}.*json") for r in json.loads(p.read_text())["results"]), key=lambda r: r["id"])


def caught(r): return bool(r["lifted"] and r["ball_speed"] >= V_MIN)                                # lifted out of its motion


def moving(cond): return [r["id"] for r in results(f"true_{cond}") if caught(r)]                  # the launches of the test (they depend on the ball and the arm only)


def show(m, cond, out):
    A = [r for r in out if r["attempt"]]; D = [r for r in A if r["ball_speed"] >= V_MIN]; q = lambda k, X=D: np.median([abs(r[k]) for r in X]) if X else np.nan
    print(f"{m:9s} {cond}: {len(out)} launches; {len(D)} attempts at a moving ball, {sum(caught(r) for r in D)} lifted = {100 * np.mean([caught(r) for r in out]):.0f} % of the launches; {len(A) - len(D)} attempts at a resting ball, {sum(r['lifted'] for r in A) - sum(caught(r) for r in D)} lifted.  "
          f"Moving, median: ball {q('ball_speed'):.2f} m/s, along {q('along_mm'):.1f} mm, across {q('across_mm'):.1f} mm, catch at {q('t_catch'):.2f} s, arm error {q('arm_error_mm'):.1f} mm, hidden pictures {q('lost_pictures'):.0f}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--methods", default="true"); ap.add_argument("--cond", default="all_real"); ap.add_argument("--train", default="B"); ap.add_argument("--n", type=int, default=0, help="only the first n launches, nothing is saved")
    ap.add_argument("--part", default="0/1", help="k/n: every n-th launch, starting with k"); ap.add_argument("--set", default="", help="planner settings, e.g. reserve=0.8,patience=6"); ap.add_argument("--ids", default="", help="comma list of launches, nothing is saved"); ap.add_argument("--data", default="dev", help="set of launches: dev, final (only after the freeze), or a rehearsal"); ap.add_argument("--tag", default="", help="prefix of the result files, needed for --set without --ids"); a = ap.parse_args(ARGS); global NAME, TAG; NAME, TAG = a.data, a.tag
    assert not a.set or a.ids or a.n or a.tag, "--set needs --tag: results with other settings must not be mixed with the test"
    if NAME == "final": from step_15a_make_final import guard, complete; guard(); assert not (a.set or a.n or a.ids or a.tag), "the final test has fixed settings"; every = complete(NAME, "C")
    arm = W.World(); OUT.mkdir(exist_ok=True); SET.update({x.split("=")[0]: float(x.split("=")[1]) for x in a.set.split(",") if x}); k, n = map(int, a.part.split("/"))
    for m in a.methods.split(","):
        name, draw = (m.split("~") + ["0"])[:2]; assert NAME != "final" or m == "true" or [r["id"] for r in results(f"true_{a.cond}")] == every, "run --methods true for all launches first"
        ids = ([int(x) for x in a.ids.split(",")] if a.ids else sorted(int(p.stem[-4:]) for p in (root / "outputs" / f"raw_60hz_c_{NAME}").glob("launch_????.npz")) if m == "true" else moving(a.cond))[k::n]; ids = ids[:a.n] if a.n else ids; t0 = time.time(); out = []; assert ids, "no launches: run --methods true first"
        for i in ids:
            raw, rec = launch(i, a.cond, int(draw)); out.append(dict(id=int(i), **trial(arm, estimator(name, a.train, a.cond, raw, i), rec, raw)))
            if a.ids: print("   ", {q: (round(v, 2) if isinstance(v, float) else v) for q, v in out[-1].items()})
        show(m, a.cond, out); print(f"    {(time.time() - t0) / len(ids):.1f} s per launch", flush=True)
        if not (a.n or a.ids): p = path((f"true_{a.cond}" if m == "true" else f"{a.train}_{a.cond}_{m}") + f".{k}of{n}.json"); assert NAME != "final" or not p.exists(), f"{p.name} exists: the test is made only once"; p.write_text(json.dumps(dict(method=m, train=a.train, cond=a.cond, results=out)))


if __name__ == "__main__": main()
