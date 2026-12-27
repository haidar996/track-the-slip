"""Pilot: can the MPPI planner of the package baseline_planner be used to compare the estimators on our launches?  DEVELOPMENT launches of simulator C only.
Run it in the planner's own environment:   ~/.venvs/mppi_planner/bin/python -B pilot.py PLANNER_FOLDER LAUNCH_FOLDER METHOD MODE N [START] [OUT.json]
Ball      follows the recorded launch (every 1 ms) until the hand touches it for the first time; from then on it is free in the planner's scene (floor friction and rolling resistance of the launch).
Camera    the recorded pictures (60 Hz, delay, noise of the condition); a picture is lost when the arm hides the ball (rays from the camera to the centre and four edge points).
METHOD    true (knows the future), synthetic@S (the future plus an artificial error, S times the mean size of the real filters; the class Synthetic of step_14a_catch.py), or roll+mu, slip+mu, imm+mu, knet, cv: the locked estimators of the project (remote.py)
MODE      own  = the planner forecasts the ball itself, straight on with the present speed (as delivered)
          path = the target path of the planner (0.6 s) comes from the estimator; hand direction and reference velocity as delivered
          full = path, and the reference velocity is that of the estimator at every step of the horizon, and the gripper may also grasp turned by 180 degrees (it is symmetric);
                 and the planner never gives the ball up: it comes back from the wall
          meet = full, and while the ball is too fast (more than VMEET m/s) or out of reach, the hand waits above the first place of the forecast where the ball is slow enough and in reach (looks 4 s ahead)
          fly  = full, and the hand comes to the ball with a flying start: it goes to a point behind the meeting point, flies along with the ball 10 cm above it and goes down within 0.3 s
          escort = full, and the hand flies along BESIDE the ball (BACK metres along its direction of motion, on the side of the robot base, HIGH metres above), so that the camera sees the ball; when the hand
                 has the place and the speed of the ball it closes in within FALL seconds; if the grasp does not start within 1 s after that, it goes back to the escort place;
                 before the meeting time it waits 8 cm higher; the reference velocity gets a feedback part GAIN * (target - hand), because the cost otherwise holds back every motion that is faster than the ball
          lean = the solution for the hidden ball (lean.py): inclined hand, approaches with a free view from the library that library.py makes (environment variable LIB), a tracking controller that helps the MPPI (guide.py), closing only
                 with a fresh picture.  All its settings stand at the top of lean.py.
VMEET (environment variable, default 0.8) is the main setting that was added; it may be chosen with perfect knowledge or with the artificial estimator only.
DRAW (environment variable, default 0): number of the noise draw (pictures, and the error of the artificial estimator).  IDS: only these launches.  MARK: fingerprint of the code (catch_run.py).  THREADS: for measuring the computing time."""
import os, sys, json, time, math; sys.dont_write_bytecode = True
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import numpy as np
from pathlib import Path
from statistics import NormalDist
DRAW = int(os.environ.get("DRAW", "0")); HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; P, LAUNCH, METHOD, MODE, N = Path(sys.argv[1]), Path(sys.argv[2]).resolve(), sys.argv[3], sys.argv[4], int(sys.argv[5]); START = int(sys.argv[6]) if len(sys.argv) > 6 else 0; SAVE = Path(sys.argv[7]).resolve() if len(sys.argv) > 7 else None; sys.argv = sys.argv[:1]
sys.path[:0] = [str(P), str(ROOT)]; os.chdir(P)
import run_grasp as RG, core as C, fast_mppi as FM, mppi as MP, numba as nb, mujoco
sys.path.insert(0, str(HERE))
nb.set_num_threads(int(os.environ.get("THREADS", "1"))); COND = "all_real"; T_END = 9.0; FULL = MODE in ("full", "meet", "fly", "escort", "lean"); VMEET = float(os.environ.get("VMEET", "0.8")); R_IN, R_OUT, HOVER, DOWN = 0.30, 0.70, 0.12, 0.35; RUN, HIGH, FALL = 0.30, float(os.environ.get("HIGH", "0.08" if MODE == "escort" else "0.10")), float(os.environ.get("FALL", "0.3")); BACK = float(os.environ.get("BACK", "0.12")); GAIN = float(os.environ.get("GAIN", "6" if MODE == "escort" else "0"))          # run-up (s), height above the ball (m) and time for going down (s) in mode fly; reach (m), height of the waiting hand above the ball (m), time for going down (s)
if MODE == "lean": RG.TRIG_VEL = float(os.environ.get("TRIGV", "0.08")); from lean import Lean                  # as delivered 0.02 m/s: made for balls of 0.06 to 0.10 m/s
if FULL: RG.R_REACH = 1e9                                   # never 'ball lost'


class True_:
    """Perfect knowledge of the future."""
    def __init__(s, z): s.z = z; s.t = None; s.ready = False
    def update(s, t, xy, valid): s.t = t; s.ready = s.ready or bool(valid)
    def forecast(s, dt): z, T = s.z, s.t + dt; return tuple(float(np.interp(T, z["t"], z[k][:, j])) for k in ("pos", "vel") for j in (0, 1))


class Synthetic(True_):
    """The same as step_14a_catch.Synthetic: true future plus a random error that grows with the path from the last picture to the target.  For choosing settings only."""
    def __init__(s, z, i, scale):
        super().__init__(z); g = np.random.default_rng([99, i] + [DRAW] * (DRAW > 0)); s.size = scale * math.exp(0.6 * NormalDist().inv_cdf(0.02 + 0.96 * (0.6180339887 * i % 1.0)) - 0.18); s.seen = 0.0; s.u = []; v = np.hypot(z["vel"][:, 0], z["vel"][:, 1])
        s.path = np.r_[0.0, np.cumsum(np.hypot(np.diff(z["pos"][:, 0]), np.diff(z["pos"][:, 1])))]; last = np.maximum.accumulate(np.where(v > 0.02, np.arange(len(v)), 0)); s.rest = float(z["t"][last[-1]]); s.way = (z["vel"][:, :2] / np.maximum(v, 1e-9)[:, None])[last]
        for tau in (0.1, 0.3):
            c, u, U = math.exp(-1 / 60 / tau), g.normal(size=2), []
            for _ in range(700): u = c * u + math.sqrt(1 - c * c) * g.normal(size=2); U.append(u)
            s.u.append(np.array(U))
    def update(s, t, xy, valid): super().update(t, xy, valid); s.seen = t if valid else s.seen
    def forecast(s, dt):
        x = super().forecast(dt); k = min(699, int(s.seen * 60 + 0.5)); T = s.t + dt; tp = s.z["t"]; way = max(0.0, float(np.interp(T, tp, s.path) - np.interp(s.seen, tp, s.path))); d = s.way[min(len(tp) - 1, int(np.searchsorted(tp, T)))]
        a, b = s.size * (0.003 * s.u[0][k] + way * (0.16 + 0.13 * max(0.0, min(T, s.rest) - s.seen)) * np.array([0.76, 0.34]) * s.u[1][k]); return x[0] + a * d[0] - b * d[1], x[1] + a * d[1] + b * d[0], x[2], x[3]


def estimator(z, i):
    if METHOD == "true": return True_(z)
    if METHOD.startswith("synthetic"): return Synthetic(z, i, float((METHOD.split("@") + ["1"])[1]))
    from remote import Remote; return Remote(METHOD, COND, i, DRAW)              # the locked estimators of the project, in their own process


class Ball(RG.GraspSim):
    """The planner's simulation with the ball of a recorded launch."""
    def __init__(s, z): s.z = z; s.touched = None; super().__init__(mode=1.0, n=(1.0, 0.0), ball=("free", 0.01)); fixed = [s.m.body(b).id for b in ("link0", "link1")]; s.moving = s.robot_geom & ~np.isin(s.m.geom_bodyid, fixed)          # bounces at the arm base are part of the recording
    def reset(s, *a, **k):
        super().reset(*a, **k); m = s.m; i = np.flatnonzero((m.pair_geom1 == s.ball_geom) & (m.pair_geom2 == s.floor_geom) | (m.pair_geom1 == s.floor_geom) & (m.pair_geom2 == s.ball_geom))[0]; mu, r = float(s.z["mu_s"]), float(s.z["a0"]) * 1.4 / 9.81 * C.R_BALL; m.pair_friction[i] = [mu, mu, 0.005, r, r]; s._drive_ball(); mujoco.mj_forward(m, s.d)
    def _drive_ball(s):
        d, z = s.d, s.z
        if s.touched is None and d.ncon and s.moving[d.contact.geom].any():
            g = d.contact.geom[:d.ncon]; r = s.moving[g].any(1) & (g == s.ball_geom).any(1)
            if r.any(): s.touched = d.time
        if s.touched is not None: return
        q, v, t = s.ball_q, s.ball_v, d.time; j = min(len(z["t"]) - 1, int(np.searchsorted(z["t"], t)))
        d.qpos[q:q + 3] = [np.interp(t, z["t"][max(0, j - 1):j + 1], z["pos"][max(0, j - 1):j + 1, n]) for n in range(3)]; d.qvel[v:v + 3] = z["vel"][j]; d.qvel[v + 3:v + 6] = z["spin"][j]


class Camera:
    """The recorded pictures.  Same interface as vision.Vision."""
    def __init__(s, sim, z, est): s.sim, s.z, s.est, s.k, s.a, s.seen, s.last = sim, z, est, 0, 0, {}, None; s.good = []; s.hidden = 0; m = sim.m; s.cam = C.CAM; s.robot = sim.robot_geom
    def covers(s, d):
        ball = d.qpos[s.sim.ball_q:s.sim.ball_q + 3].copy(); u = ball - s.cam; u /= np.linalg.norm(u); a = np.cross(u, [1.0, 0, 0]); a /= np.linalg.norm(a); b = np.cross(u, a); g = np.zeros(1, np.int32); R = C.R_BALL
        for o in (np.zeros(3), a * R, -a * R, b * R, -b * R):
            v = ball + 0.98 * o - s.cam; x = mujoco.mj_ray(s.sim.m, d, s.cam, v, None, 1, s.sim.m.geom_bodyid[s.sim.ball_geom], g)
            if x >= 0 and s.robot[g[0]] and x < 1 - R / np.linalg.norm(v): return True
        return False
    def tick(s, d):
        z = s.z
        while s.k < len(z["t_capture"]) and z["t_capture"][s.k] <= d.time:
            ok = bool(z["valid"][s.k]) and not (s.sim.touched is not None or s.covers(d)); s.seen[s.k] = ok; s.good += [float(z["t_capture"][s.k])] if ok else []; s.hidden += bool(z["valid"][s.k]) and not ok; s.last = dict(t=float(z["t_capture"][s.k]), accepted=ok, lost=not bool(z["valid"][s.k])); s.k += 1
        s.deliver(d.time)
    def deliver(s, now):
        z = s.z
        while s.a < s.k and z["t_arrival"][s.a] <= now: s.est.update(float(z["t_capture"][s.a]), z["xy"][s.a], s.seen[s.a]); s.a += 1
    def estimate(s, t): return np.array(s.est.forecast(t - s.est.t), float) if s.est.ready else None


def cost_with_velocities():
    """The compiled cost of the planner, only with one reference velocity per step instead of one for the whole horizon."""
    import inspect
    src = inspect.getsource(FM.rollout_cost.py_func); src = src[src.index("def rollout_cost"):]; a = "f_vel = abs(v0 - v_ref[0]) + abs(v1 - v_ref[1]) + abs(v2 - v_ref[2])"; assert src.count(a) == 1; src = "import numpy as np, numba as nb\n\n\n@nb.njit(parallel=True, cache=True)\n" + src.replace(a, a.replace("v_ref[", "v_ref[t, "))
    if "NUMBA_CACHE_DIR" not in os.environ: ns = {}; exec(src.replace(", cache=True", ""), ns); return ns["rollout_cost"]
    f = Path(os.environ["NUMBA_CACHE_DIR"]) / "cost_with_velocities.py"; f.parent.mkdir(parents=True, exist_ok=True)          # as a file, so that numba keeps the compiled version (30 s faster start)
    if not f.exists() or f.read_text() != src: g = f.with_suffix(f".{os.getpid()}"); g.write_text(src); g.replace(f)
    sys.path.insert(0, str(f.parent)); import cost_with_velocities as M; return M.rollout_cost




def adapt(gc, est):
    """The target path (and in mode full also the velocities) from the estimator."""
    at = lambda T: est.forecast(T - est.t); tgt = gc.tgt
    if MODE == "own": return
    if MODE == "lean": gc.ctrl.solve = Lean(gc, est, os.environ["LIB"]).solve; return
    def horizon(H, dt=C.T_CTRL, delay=C.T_CTRL):
        t = gc.sim.d.time; X = np.array([at(t + delay + i * dt) for i in range(H + 1)]); z = np.full(H + 1, C.R_BALL)
        if MODE == "meet":
            T = t + delay + np.arange(H + 1) * dt; tm = gc.meet
            if tm is not None and tm > T[0]:
                m = np.array(at(tm)); w = T < tm; X[w] = m; X[w, 2:] = 0.0; s = np.clip((T - (tm - DOWN)) / DOWN, 0.0, 1.0); z = z + HOVER * (1 - s) * w
        gc.vz = np.zeros(H + 1)
        if MODE == "fly" and gc.meet is not None:
            T = t + delay + np.arange(H + 1) * dt; tm = gc.meet; m = np.array(at(tm)); w = T < tm; u = np.clip(T[w] - tm, -RUN, 0.0); X[w, :2] = m[:2] + np.outer(u, m[2:]); X[w, 2:] = np.outer(T[w] - tm > -RUN, m[2:])
            s = np.clip((T - tm) / FALL, 0.0, 1.0); z = z + HIGH * (1 - s); gc.vz = np.where((s > 0) & (s < 1), -HIGH / FALL, 0.0)
        if MODE == "escort" and gc.meet is not None:
            T = t + delay + np.arange(H + 1) * dt; tm = gc.meet; m = np.array(at(tm)); w = T < tm; u = np.clip(T[w] - tm, -RUN, 0.0); X[w, :2] = m[:2] + np.outer(u, m[2:]); X[w, 2:] = np.outer(T[w] - tm > -RUN, m[2:])
            d = side(X); s = np.zeros(H + 1) if gc.close is None else np.clip((T - gc.close) / FALL, 0.0, 1.0); g, dg = 3 * s ** 2 - 2 * s ** 3, 6 * s * (1 - s) / FALL; X[:, :2] += BACK * (1 - g)[:, None] * d; X[:, 2:] -= BACK * dg[:, None] * d; z = z + HIGH * (1 - g) + 0.08 * np.clip((tm - T) / 0.3, 0.0, 1.0); gc.vz = -HIGH * dg - np.where((T < tm) & (T > tm - 0.3), 0.08 / 0.3, 0.0)
        gc.path = X; return np.c_[X[:, :2], z]
    def side(X):
        """Unit vectors from the ball to the escort place: along the motion, on the side of the robot base (the camera hangs above the base, so the arm hides what lies between the hand and the base)."""
        v = np.hypot(X[:, 2], X[:, 3]); d = np.where(v[:, None] > 0.05, X[:, 2:] / np.maximum(v, 1e-9)[:, None], gc.dir); r = X[:, :2] / np.linalg.norm(X[:, :2], axis=1)[:, None]; c = float(np.mean((d * r).sum(1)))
        if gc.sign is None or (gc.close is None and abs(c) > 0.35 and gc.sign * c > 0): h = gc._tcp()[0][:2] - X[0, :2]; gc.sign = -np.sign(c) if abs(c) > 0.35 else (np.sign(h @ d[0]) or 1.0)
        if v[0] > 0.05: gc.dir = d[0]
        return gc.sign * d
    tgt.horizon = horizon
    if not FULL: return
    if MODE in ("meet", "fly", "escort"):
        gc.meet = gc.down = gc.close = gc.sign = None; gc.dir = np.array([1.0, 0.0]); update = tgt.update
        def look(t, q, p_ball, v_ball, a_ball=None, force=False):
            """First time from now on at which the ball is slow enough and in reach; the posture is chosen for the ball at that time."""
            if t - tgt.t_last >= C.T_SELECT - 1e-9:
                gc.meet = None; x = at(t)
                if MODE in ("fly", "escort") and gc.down is not None and np.hypot(x[0], x[1]) < 0.80 and np.hypot(x[2], x[3]) < VMEET + 0.1: gc.meet = gc.down          # the hand is already going down: go on, also a little outside of the reach
                for T in () if gc.meet is not None else np.arange(t, t + 4.0, 0.05):
                    x = at(T); r = np.hypot(x[0], x[1])
                    if np.hypot(x[2], x[3]) <= VMEET and R_IN <= r <= R_OUT: gc.meet = float(T); break
                if MODE == "escort" and gc.meet is not None and gc.meet <= t + 0.02 and gc.state in ("TRACK", "APPROACH"):
                    ph, vh = gc._tcp(); e = side(np.array([x]))[0]
                    if gc.close is None and np.linalg.norm(ph - np.r_[np.array(x[:2]) + BACK * e, C.R_BALL + HIGH]) < 0.03 and np.linalg.norm(vh[:2] - x[2:]) < 0.12: gc.close = t; gc.closings = getattr(gc, "closings", 0) + 1
                    elif gc.close is not None and t - gc.close > FALL + 1.0: gc.close = None
                if gc.state == "REOBSERVE" or gc.meet is None: gc.close = None
                if MODE in ("fly", "escort"): gc.down = gc.meet if gc.meet is not None and gc.meet <= t + 0.06 else None
                if gc.meet is None: tgt.t_last = t; return False
                if gc.meet > t: x = at(gc.meet); p_ball, v_ball = np.array([x[0], x[1], C.R_BALL]), np.array([x[2], x[3], 0.0])
            return update(t, q, p_ball, v_ball, a_ball, force)
        tgt.update = look
    solve = gc.ctrl.solve
    def with_velocities(q0, qd0, p_tar, R_tar, v_ref, q_star):
        if MODE in ("meet", "fly", "escort") and gc.meet is None: p_tar = np.tile(gc._tcp()[0], (len(p_tar), 1)); gc.path[:, 2:] = 0.0                # nothing to catch in the next 4 s: stay
        extra = v_ref - np.r_[gc.vis.estimate(gc.sim.d.time)[2:4], 0.0]; V = np.c_[gc.path[1:, 2:], gc.vz[1:]] + (extra if MODE not in ("fly", "escort") else 0.0)
        if GAIN and gc.meet is not None: e = p_tar[0] - gc._tcp()[0]; e *= min(1.0, 0.10 / max(1e-9, np.linalg.norm(e))); V = V + GAIN * np.exp(-GAIN * C.T_CTRL * np.arange(1, len(V) + 1))[:, None] * e
        return solve(q0, qd0, p_tar, R_tar, V, q_star)
    gc.ctrl.solve = with_velocities


if FULL:
    FM.rollout_cost = cost_with_velocities(); init = FM.MPPI._costs
    FM.MPPI._costs = lambda s, q0, qd0, U, p, R, v, q, g=None: init(s, q0, qd0, U, p, R, np.tile(v, (U.shape[1], 1)) if np.ndim(v) == 1 else v, q, g)
    _pose = C.grasp_orientation; LAST = {}
    def symmetric(v):
        """The gripper is symmetric: take the direction that needs the smaller turn from the last one."""
        R = _pose(v if np.hypot(v[0], v[1]) > 0.05 or "x" not in LAST else -LAST["x"]); R = R if "x" not in LAST or R[:, 0] @ LAST["x"] >= 0 else R @ np.diag([-1.0, -1.0, 1.0]); LAST["x"] = R[:, 0].copy(); return R
    C.grasp_orientation = symmetric


def trial(i):
    z = dict(np.load(LAUNCH / f"launch_{i:04d}.npz")); z.update({k: z[f"{k}_{DRAW}"] for k in ("t_capture", "t_arrival", "xy", "valid")}); est = estimator(z, i); sim = Ball(z); sim.reset(C.Q_HOME, ball_x0=float(z["pos"][0, 0]), ball_y0=float(z["pos"][0, 1])); cam = Camera(sim, z, est); w0 = time.time()
    if FULL: LAST.clear()
    gc = RG.GraspController(sim, cam, seed=0, approach=os.environ.get("APPROACH", "dbpf")); adapt(gc, est); error = ""; speed = lambda t: float(np.hypot(*[np.interp(t, z["t"], z["vel"][:, j]) for j in (0, 1)]))
    try:
        for _ in range(int(T_END / C.T_CTRL)):
            if gc.state == "DONE" or not np.isfinite(sim.d.qpos).all() or np.abs(sim.d.qpos[sim.ball_q:sim.ball_q + 2]).max() > 1.6: break
            gc.step(); t = sim.d.time
            if FULL and gc.state in ("TRACK", "APPROACH", "REOBSERVE") and t > 1 and speed(t) < 0.02 and (MODE == "full" or gc.meet is None) and np.hypot(*sim.d.qpos[sim.ball_q:sim.ball_q + 2]) > 0.8: break          # the ball rests out of reach
            if t > 7.0 and gc.state in ("TRACK", "APPROACH", "REOBSERVE"): break
    except Exception as e: error = repr(e)[:90]
    r = RG.evaluate(gc); g = [t for t, s in gc.events if s == "GRASP"]; L = gc.log; gap = np.linalg.norm(np.array(L["p_ball"]) - np.array(L["p_tcp"]), axis=1); T = np.array(L["t"]); last = g[-1] if g else np.nan
    gap_at = lambda x: 1000 * np.linalg.norm((np.array(L["p_ball"]) - np.array(L["p_tcp"]))[int(np.searchsorted(T, x - 1e-6))][:2])
    return dict(id=i, success=bool(r["success"]), attempts=len(g), t_first=g[0] if g else None, speed_first=speed(g[0]) if g else None, t_grasp=last if g else None, speed_grasp=speed(last) if g else None, touched=sim.touched, speed_touch=speed(sim.touched) if sim.touched else None, closest_mm=float(1000 * gap.min()), t_closest=float(T[gap.argmin()]), hidden=cam.hidden, blind=(last - max([x for x in cam.good if x <= last], default=np.nan)) if g else None, clears=getattr(gc, "clears", []), picks=[[float(v) for v in x] for x in getattr(gc, "picks", [])], offset_mm=float(gap_at(last)) if g else None, offsets_mm=[float(gap_at(x)) for x in g], speeds=[speed(x) for x in g], contacts={k: sim.log[k] for k in ("self", "ground", "ball_other", "ball_before_trigger")}, states=[s for _, s in gc.events], error=error, ms=[round(1000 * float(f(gc.clock)), 2) for f in (np.mean, lambda x: np.percentile(x, 99), np.max)] if getattr(gc, "clock", []) else None, seconds=round(time.time() - w0, 1))


if __name__ == "__main__":
    ids = [int(x) for x in os.environ["IDS"].split(",")] if "IDS" in os.environ else json.loads((LAUNCH / "ids.json").read_text())[START:START + N]; out = []; MARK = os.environ.get("MARK", "")
    if SAVE and SAVE.exists(): old = json.loads(SAVE.read_text()); assert old["mark"] == MARK != "", f"{SAVE.name} was made with other code"; out = old["results"]          # goes on after an interruption
    for i in [i for i in ids if i not in {r["id"] for r in out}]:
        out.append(trial(i)); r = out[-1]; f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
        print(f"{METHOD} {MODE} launch {i:3d}: {'LIFTED' if r['success'] else 'no    '} attempts {r['attempts']}, first at {f(r['t_first'])} s with ball {f(r['speed_first'])} m/s, last at {f(r['t_grasp'])} s with ball {f(r['speed_grasp'])} m/s; touched {f(r['touched'])} s; closest {r['closest_mm']:.0f} mm; blind {f(r['blind'])} s, true offset {f(r['offset_mm'], 0)} mm; {'-'.join(s[:3] for s in r['states'])[:60]} {r['error']} ({r['seconds']} s)", flush=True)
        if SAVE: part = SAVE.with_suffix(".part"); part.write_text(json.dumps(dict(method=METHOD, mode=MODE, draw=DRAW, mark=MARK, results=out))); part.replace(SAVE)
    ok = [r for r in out if r["success"]]; mv = [r for r in ok if r["speed_grasp"] >= 0.1]; print(f"{METHOD} {MODE}: {len(ok)} of {len(out)} lifted, {len(mv)} of them moving (at least 0.1 m/s); {np.mean([r['seconds'] for r in out]):.1f} s per launch")
