"""Two opponents of the slip-aware filter (plan step 4), learned and scored with exactly the same code and data as slipkf.py:

imm   Interacting-multiple-model filter in the style of the RoboCup A-Team paper 2023 (section 1.4), the closest published method.  Two modes with
      their own friction: ROLLING (deceleration a0 (1 + k |v|)) and SLIDING (constant deceleration a_sl g against the velocity), each a Kalman
      filter with its own process noise; no spin.  The paper has more modes for kicks and for robots; nothing kicks the ball here.
      Favourable changes for the IMM: the paper starts sliding only after a kick; here the ball may also slide at the start (probability p0) and
      after every bounce (probability p_b), or at any other time at a small rate r_s.  Walls and arm are known, so a bounce is computed in both modes instead of being a mode of its own.
      Sliding ends at the rate 1 / tau.  Forecast: both modes move on and keep changing with these probabilities; the answer is their mean.
cv    Constant-velocity Kalman filter without walls (the floor of the comparison).

Same interface as slipkf.py, so experiments/step_10b_learn.py can learn both (see experiments/step_11a_learn_opponents.py).
"""
import ctypes, hashlib, math, os, subprocess
from pathlib import Path
import numpy as np
import slipkf as S
from slipkf import geometry, make_data, EVERY, WARM, FLAGS, _p

# numbers of slipkf.SPEC (same order) and behind them those of the IMM: (log scale, start, low, high, group)
SPEC = dict(S.SPEC, a_sl=(1, .2, .03, 1.5, "imm"), p0=(0, .5, 0., 1., "imm"), p_b=(0, .5, 0., 1., "imm"), tau=(1, .2, .01, 3., "imm"), q_sl=(1, .3, 1e-5, 50., "imm"), r_s=(1, .1, 1e-6, 20., "imm"))
NAMES = list(SPEC); LOG = np.array([bool(v[0]) for v in SPEC.values()])


def _load_core():
    here = Path(__file__).parent; src = here / "immkf_core.cpp"; h = hashlib.sha1(src.read_bytes() + (here / "slipkf_core.cpp").read_bytes() + " ".join(FLAGS).encode()).hexdigest()[:12]; so = here / "outputs" / "build" / f"immkf_core_{h}.so"
    if not so.exists(): so.parent.mkdir(parents=True, exist_ok=True); tmp = so.with_suffix(f".tmp{os.getpid()}"); subprocess.run(["g++", *FLAGS, "-o", str(tmp), str(src)], check=True); tmp.rename(so)
    return ctypes.CDLL(str(so))


_core = _load_core()


def active(cv, mu, E=False):
    """Names of the learned numbers: (True, False) constant velocity, (False, mu) IMM without / with adaptive friction."""
    return ["sigma", "q"] if cv else [n for n in NAMES if SPEC[n][4] in {"all", "roll", "imm"} | ({"mu"} if mu else set())]


def default(cv, mu, E=False): a = active(cv, mu); return {n: float(SPEC[n][1]) if n in a else 0.0 for n in NAMES}
def to_vec(th): return np.array([math.log(th[n]) if SPEC[n][0] and th[n] > 0 else th[n] for n in NAMES])
def to_params(vec, on): return {n: (math.exp(vec[i]) if SPEC[n][0] else float(vec[i])) if on[i] else 0.0 for i, n in enumerate(NAMES)}
def _th(th): return np.array([float(th.get(n, 0.0)) for n in NAMES])


def _batch(th, D, geo, cv, nsub, ids, act, threads):
    ids = np.arange(D["n"], dtype=np.int32) if ids is None else np.ascontiguousarray(ids, np.int32); hs = D["hs"]; H = np.array(hs, float); nst = np.array([math.ceil((h - g) / 0.01 - 1e-9) for g, h in zip((0.0, *hs[:-1]), hs)], np.int32)
    t = _th(th); e = np.zeros((len(ids), len(hs))); a = np.zeros(1, np.int32) if act is None else np.ascontiguousarray(act, np.int32); de = None if act is None else np.zeros((len(ids), len(a)))
    err = _core.immkf_batch(len(ids), _p(ids), *(_p(D[k]) for k in ("nb", "off", "k2", "z12", "dt12", "z", "use", "dt", "ok", "tg", "tau")), len(hs), _p(H), _p(nst), _p(t), _p(geo), int(cv), nsub, len(a), _p(a), _p(e), None if de is None else _p(de), threads)
    assert err == 0, "too many horizons or numbers"; return ids, e, de


def launch_rms(th, D, geo, cv, nsub=1, ids=None, threads=1):
    """RMS forecast error of every launch (m), shape (launches, horizons); nan where nothing is scored."""
    ids, e, _ = _batch(th, D, geo, cv, nsub, ids, None, threads); n = D["count"][ids]; return np.sqrt(np.where(n > 0, e / np.maximum(n, 1), np.nan))


def loss_grad(vec, on, D, geo, cv, nsub=1, ids=None, threads=1):
    """Mean over launches of the first horizon's RMS and its exact gradient (as slipkf.loss_grad)."""
    th = to_params(vec, on); act = np.flatnonzero(on); ids, e, de = _batch(th, D, geo, cv, nsub, ids, act, threads); n = D["count"][ids, 0]; g = n > 0; r = np.sqrt(e[g, 0] / n[g])
    out = np.zeros(len(NAMES)); out[act] = (de[g] / (2 * n[g] * r)[:, None]).mean(0) * np.where(LOG[act], _th(th)[act], 1.0); return r.mean(), out


class IMMKF(S.SlipKF):
    """Online use of the IMM, same interface as slipkf.SlipKF.  .p_slide = probability that the ball slides."""

    def __init__(self, numbers, L=1.22, obs=(-0.041, 0.0, 0.143, 0.125)):
        self.th = _th(numbers); self.ths = self.th.copy(); self.ths[NAMES.index("k")] = 0.0; self.geo = geometry(L, obs); self.F, self._out = np.zeros(_core.immkf_size()), np.zeros(4); self.reset()

    @property
    def p_slide(self): return float(self.F[-1])

    def update(self, t, xy, valid=True):
        z = None if not valid or xy is None else np.array(xy, float); d = ctypes.c_double
        if z is not None and self._last is not None and z[0] == self._last[0] and z[1] == self._last[1]: z = None
        elif z is not None: self._last = z
        if self._on:
            n = max(1, math.ceil((t - self.t) / 0.02 - 1e-9))
            for i in range(n): _core.immkf_frame(_p(self.F), d((t - self.t) / n), _p(self._last), int(z is not None and i == n - 1), _p(self.th), _p(self.ths), _p(self.geo))
        elif z is not None and self._z1 is None: self._z1, self._t1 = z, t
        elif z is not None: _core.immkf_start(_p(self.F), _p(self._z1), _p(z), d(t - self._t1), _p(self.th)); self._on = True
        self.t = t; self.ready = self._on and t - self._t1 >= WARM

    def forecast(self, dt): _core.immkf_forecast(_p(self.F), ctypes.c_double(dt), max(1, math.ceil(dt / 0.01 - 1e-9)), _p(self.th), _p(self.ths), _p(self.geo), _p(self._out)); return tuple(self._out.tolist())
