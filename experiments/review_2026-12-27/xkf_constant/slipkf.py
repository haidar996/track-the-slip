"""EXTENDED COPY of slipkf.py (2026-12-25, docs/plan_limits_2026-12-25.md).  The original is locked and stays unchanged; this copy has the same name so that the locked learning program can be used as it is.
Additions: see slipkf_core.cpp in this folder.  The environment variable XKF names the additions that are learned, e.g. XKF=lam,kap,hop,bank ; all others are 0 = off.

Slip-aware Kalman filter and its rolling-only twin in ONE code path (docs/step3_design.md).  Fast C++ core (slipkf_core.cpp), exact derivatives.

State  s = (x, y, vx, vy, wx, wy, wz, l, d, height, vertical speed):  w = radius * spin (m/s), l = log rolling deceleration, d = restitution offset.
Laws   slip=True : slide -> roll on the floor (friction mu_s), rolling deceleration a0 (1 + k |v|), rigid-sphere impact with Coulomb friction
                   mu_w at the walls and the arm box (textbook 2/7 sticking limit in both directions).  A rolling ball has w = A v, so the spin is
                   known BEFORE an impact and is carried THROUGH it; the slip after the impact follows from it.
       slip=False: the ball always rolls: same deceleration, normal restitution, tangential speed times c_t.  No spin.
Both laws share initialisation, noise model, update, forecast and learning goal.  Adaptive friction = random walk on l (s_l, q_mu),
adaptive restitution = random walk on d at impacts (s_E, q_E); both are switched off by setting these numbers to 0.
Nothing here uses simulator truth: all numbers are learned from training launches (experiments/step_10b_learn.py).
slipkf_jax.py is an independent implementation of the same equations, used only as a check.  The frozen estimators in estimators/ are not touched.
"""
import ctypes, hashlib, math, os, subprocess
from pathlib import Path
import numpy as np

NX, EVERY, WARM = 11, 6, 0.1
ON = set(filter(None, os.environ.get("XKF", "").split(","))); assert ON <= {"lam", "kap", "hop", "grip", "bank", "bend", "blank", "forget", "mid", "back", "fast", "freeze"}, ON; _g = lambda n: "slip" if n in ON else "off"
# name: (log scale, start, low, high, group).  Starts are generic guesses for a small ball, the same for every physics and camera condition.
# 2026-12-23: upper limits of k, q_mu, s_l and s_E widened after the small test (70 launches), because filters of both laws ran into them.
SPEC = dict(sigma=(1, .01, 1e-4, .1, "all"), q=(1, .3, 1e-5, 50., "all"), sig_b=(1, .1, 1e-3, 1., "all"), a0=(1, .4, .05, 3., "all"),
            k=(0, .02, 0., 3., "all"), e_wall=(0, .7, .2, .99, "all"), e_arm=(0, .7, .2, .99, "all"), beta=(0, .01, 0., .15, "all"),
            c_t=(0, 1., .3, 1.1, "roll"),
            mu_s=(1, .2, .03, 1.5, "slip"), mu_w=(1, .2, .01, 1., "slip"), q_w=(1, .3, 1e-5, 50., "slip"), sig_w=(1, .15, 1e-3, 1., "slip"),
            s0=(1, .4, .02, 2., "slip"), s_m=(0, .3, 0., 1., "slip"),
            s_l=(1, .6, .01, 10., "mu"), q_mu=(1, 1e-3, 1e-9, 100., "mu"), s_E=(1, .12, .005, 3., "E"), q_E=(1, 1e-3, 1e-8, .2, "E"),
            lam=(0, .3, 0., 1., _g("lam")), kap=(1, .5, .2, 1., _g("kap")), hop=(0, 1., 0., 3., "all" if "hop" in ON else "off"), grip=(0, .1, 0., 1., _g("grip")), cn=(1, .05, 1e-4, 100., _g("bank")), b0=(0, 0., -8., 8., _g("bank")), b1=(0, 0., -8., 8., _g("bank")),
            vb=(1, 1.5, .1, 20., "all" if "bend" in ON else "off"), pb=(0, .5, 0., 3., "all" if "bend" in ON else "off"), ef=(0, .5, 0., .9, "all" if "hop" in ON else "off"),
            tb=(1, .05, .001, 1., _g("blank")), fg=(1, 1., .01, 50., _g("forget")), sh2=(0, .5, .05, 1., _g("mid")), sh3=(0, 1., .5, 2., _g("back")), bv=(0, .3, 0., 5., _g("fast")), fz=(0, 1., 1., 1., _g("freeze")), rho_n=(0, 1., -1., 3., "off"), rho_t=(0, 1., -2., 2., "off"))
if "bend" in ON: SPEC["beta"] = (*SPEC["beta"][:4], "off")
if "bank" in ON: SPEC["s_m"] = (*SPEC["s_m"][:4], "off")          # the three starts have fixed shares of sliding
NAMES = list(SPEC)
LOG = np.array([bool(v[0]) for v in SPEC.values()])
FLAGS = ["-O3", "-march=native", "-std=c++17", "-fopenmp", "-fno-math-errno", "-fno-trapping-math", "-shared", "-fPIC"]


def _load_core():
    """Compile slipkf_core.cpp on first use (about 1 min) and load it."""
    src = Path(__file__).with_name("slipkf_core.cpp"); so = Path(__file__).resolve().parents[3] / "outputs" / "review_constant_slip" / "build" / f"xkf_core_{hashlib.sha1(src.read_bytes() + ' '.join(FLAGS).encode()).hexdigest()[:12]}.so"
    if not so.exists(): so.parent.mkdir(parents=True, exist_ok=True); tmp = so.with_suffix(f".tmp{os.getpid()}"); subprocess.run(["g++", *FLAGS, "-o", str(tmp), str(src)], check=True); tmp.rename(so)
    return ctypes.CDLL(str(so))


_core = _load_core()
_p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
_f = lambda a: np.ascontiguousarray(a, float)


def active(slip, mu, E):
    """Names of the learned numbers of one of the 8 filters."""
    g = {"all", "slip" if slip else "roll"} | ({"mu"} if mu else set()) | ({"E"} if E else set())
    return [n for n in NAMES if SPEC[n][4] in g]


def default(slip, mu, E):
    a = active(slip, mu, E); return {n: (0.0 if SPEC[n][4] in ("mu", "E", "off") and n not in a else float(SPEC[n][1])) for n in NAMES}


def to_vec(th): return np.array([math.log(th[n]) if SPEC[n][0] and th[n] > 0 else th[n] for n in NAMES])
def to_params(vec, on): return {n: (math.exp(vec[i]) if SPEC[n][0] else float(vec[i])) if on[i] else 0.0 for i, n in enumerate(NAMES)}
def _th(th): return np.array([float(th.get(n, 0.0)) for n in NAMES])


def geometry(L, obs):
    """Wall limit of the ball centre and arm box (cx, cy, hx, hy), or obs=None for an arena without arm."""
    return np.array([L, *(obs if obs is not None else (0.0, 0.0, 0.1, 0.1)), float(obs is not None)], float)


def make_data(recs, hs, prepare):
    """Launch records (dataset.apply_condition) -> flat arrays of all launches.  Targets and scored frames come from `prepare`
    (estimators.ekf_mu_batch.prepare), i.e. the definition used for all earlier results: every 6th frame, at least 0.1 s after the first
    detection, true speed >= 0.05 m/s.  Bit-identical repeated detections are not used as measurements (as in the earlier filters)."""
    A = [prepare(recs, horizon=h) for h in hs]; t, Z, V, ta = A[0]["t"], A[0]["Z"], A[0]["V"].copy(), A[0]["ta"]; B, T = V.shape; K = np.arange(T)
    for b in range(B):
        last = np.full(2, np.nan)
        for k in np.flatnonzero(V[b]):
            if np.array_equal(Z[b, k], last): V[b, k] = False
            else: last = Z[b, k]
    two = V.sum(1) > 1; k1 = np.array([np.flatnonzero(v)[0] if q else 0 for v, q in zip(V, two)]); k2 = np.array([np.flatnonzero(v)[1] if q else T for v, q in zip(V, two)])
    ok = np.stack([a["ok"] for a in A], -1) & ((K[None] >= k2[:, None]) & (t[None] - t[k1][:, None] >= WARM) & (K % EVERY == 0)[None])[..., None]
    nb = np.array([np.flatnonzero(o.any(-1))[-1] // EVERY + 1 if o.any() else 0 for o in ok]); F = [np.arange(EVERY * n) for n in nb]; S = [EVERY * np.arange(n) for n in nb]; i = np.arange(B); c = np.minimum(k2, T - 1)
    cat = lambda a, I: np.concatenate([a[b][I[b]] for b in range(B)]); tg = np.stack([a["target"] for a in A], -2); one = lambda a: [a] * B; dt = np.diff(t, prepend=t[0])
    return dict(n=B, hs=tuple(hs), count=ok.sum(1), nb=nb.astype(np.int32), off=np.r_[0, np.cumsum(EVERY * nb)[:-1]].astype(np.int32), k2=k2.astype(np.int32), z12=_f(np.c_[Z[i, k1], Z[i, c]]), dt12=_f(np.where(two, t[c] - t[k1], 1 / 60)),
                z=_f(cat(Z, F)), use=cat(V, F).astype(np.uint8), dt=_f(cat(one(dt), F)), ok=cat(ok, S).astype(np.uint8), tg=_f(cat(tg, S)), tau=_f(cat(one(ta - t), S)))


def _batch(th, D, geo, slip, nsub, ids, act, threads):
    ids = np.arange(D["n"], dtype=np.int32) if ids is None else np.ascontiguousarray(ids, np.int32); hs = D["hs"]; H = np.array(hs, float); nst = np.array([math.ceil((h - g) / 0.01 - 1e-9) for g, h in zip((0.0, *hs[:-1]), hs)], np.int32)
    t = _th(th); e = np.zeros((len(ids), len(hs))); a = np.zeros(1, np.int32) if act is None else np.ascontiguousarray(act, np.int32); de = None if act is None else np.zeros((len(ids), len(a)))
    err = _core.slipkf_batch(len(ids), _p(ids), *(_p(D[k]) for k in ("nb", "off", "k2", "z12", "dt12", "z", "use", "dt", "ok", "tg", "tau")), len(hs), _p(H), _p(nst), _p(t), _p(geo), int(slip), nsub, len(a), _p(a), _p(e), None if de is None else _p(de), threads, _p(D["cam"]) if "cam" in D else None)
    assert err == 0, "too many horizons or numbers"; return ids, e, de


def launch_rms(th, D, geo, slip, nsub=1, ids=None, threads=1):
    """RMS forecast error of every launch (m), shape (launches, horizons); nan where nothing is scored."""
    ids, e, _ = _batch(th, D, geo, slip, nsub, ids, None, threads); n = D["count"][ids]; return np.sqrt(np.where(n > 0, e / np.maximum(n, 1), np.nan))


def loss_grad(vec, on, D, geo, slip, nsub=1, ids=None, threads=1):
    """Mean over launches of the first horizon's RMS, and its exact gradient with respect to vec (log scale where SPEC says so; 0 where `on` is False)."""
    th = to_params(vec, on); act = np.flatnonzero(on); ids, e, de = _batch(th, D, geo, slip, nsub, ids, act, threads); n = D["count"][ids, 0]; g = n > 0; r = np.sqrt(e[g, 0] / n[g])
    out = np.zeros(len(NAMES)); out[act] = (de[g] / (2 * n[g] * r)[:, None]).mean(0) * np.where(LOG[act], _th(th)[act], 1.0); return r.mean(), out


class SlipKF:
    """Online use, one launch.  Same interface as the estimators in estimators/: update(t, xy, valid) for every camera frame, .ready, .t,
    forecast(dt) -> (x, y, vx, vy).  numbers: the learned numbers of one filter (step_10b_learn.py); missing ones are switched off (0)."""

    def __init__(self, numbers, slip, L=1.22, obs=(-0.041, 0.0, 0.143, 0.125), nsub=1, cam=(0.0, 0.0, 0.0)):
        self.th = _th(numbers); self.geo = geometry(L, obs); self.slip = int(slip); self.nsub = nsub; self.cam = np.array(cam, float); self._S, self._P, self._tmp = np.zeros(NX), np.zeros((NX, NX)), np.zeros(NX); self.reset()

    def reset(self): self.t = self._t1 = self._z1 = self._last = None; self.ready = self._on = False

    def update(self, t, xy, valid=True):
        z = None if not valid or xy is None else np.array(xy, float); d = ctypes.c_double
        if z is not None and self._last is not None and z[0] == self._last[0] and z[1] == self._last[1]: z = None      # a repeated detection is not new information
        elif z is not None: self._last = z
        if self._on:
            n = max(1, math.ceil((t - self.t) / 0.02 - 1e-9))           # a long gap between frames is bridged in steps of at most 20 ms
            for i in range(n): _core.slipkf_frame_cam(_p(self._S), _p(self._P), d((t - self.t) / n), _p(self._last), int(z is not None and i == n - 1), _p(self.th), _p(self.geo), self.slip, self.nsub, _p(self.cam))
        elif z is not None and self._z1 is None: self._z1, self._t1 = z, t
        elif z is not None: _core.slipkf_start(_p(self._z1), _p(z), d(t - self._t1), _p(self.th), self.slip, _p(self._S), _p(self._P)); self._on = True
        self.t = t; self.ready = self._on and t - self._t1 >= WARM

    def forecast(self, dt):
        self._tmp[:] = self._S; _core.slipkf_move(_p(self._tmp), ctypes.c_double(dt), max(1, math.ceil(dt / 0.01 - 1e-9)), _p(self.th), _p(self.geo), self.slip); return tuple(self._tmp[:4].tolist())
