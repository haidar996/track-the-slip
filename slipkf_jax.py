"""Independent JAX implementation of the filters in slipkf.py (same equations, reverse-mode derivatives).  Used ONLY as a check of the C++ core
(experiments/step_10a_check_slipkf.py jax); learning with it would take days on a laptop."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import math
from functools import partial
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

from slipkf import SPEC, NAMES, NX, EVERY, WARM, active, default
G = 9.81


def _norm(a, b):
    """Length with a safe derivative (0) at zero, and 'is not zero'."""
    q = a * a + b * b; nz = q > 1e-20; return jnp.where(nz, jnp.sqrt(jnp.where(nz, q, 1.0)), 0.0), nz


def _free(s, h, th, slip):
    """Exact motion on the floor for a time h (no walls): slide until the slip is gone, then roll."""
    x, y, vx, vy, wx, wy, wz, l, d = s; t2 = h
    if slip:
        mg = th["mu_s"] * G; ux, uy = vx - wy, vy + wx; su, nz = _norm(ux, uy); sd = jnp.where(nz, su, 1.0); cx, cy = ux / sd, uy / sd
        t1 = su / (3.5 * mg); rolls = t1 < h
        # the slip ends inside the step: the total impulse is -u/3.5 (no singular direction at u = 0, exact derivative while rolling) ...
        a = (x + vx * t1 - ux * t1 / 7.0, y + vy * t1 - uy * t1 / 7.0, vx - ux / 3.5, vy - uy / 3.5)
        # ... or the ball slides during the whole step
        b = (x + vx * h - 0.5 * mg * cx * h * h, y + vy * h - 0.5 * mg * cy * h * h, vx - mg * cx * h, vy - mg * cy * h)
        x, y, vx, vy = (jnp.where(rolls, p, q) for p, q in zip(a, b)); t2 = jnp.where(rolls, h - t1, 0.0)
        wxs, wys = wx - 2.5 * mg * cy * h, wy + 2.5 * mg * cx * h
    sp, nz = _norm(vx, vy); sd = jnp.where(nz, sp, 1.0); cx, cy = vx / sd, vy / sd
    a = jnp.exp(l) * (1.0 + th["k"] * sp); t3 = jnp.minimum(t2, sp / a)
    x, y, vx, vy = x + vx * t3 - 0.5 * a * cx * t3 * t3, y + vy * t3 - 0.5 * a * cy * t3 * t3, vx - a * cx * t3, vy - a * cy * t3
    if slip: wx, wy = jnp.where(rolls, -vy, wxs), jnp.where(rolls, vx, wys)
    return x, y, vx, vy, wx, wy, wz, l, d


def _impact(s, mx, my, e0, th, slip):
    """State right after hitting a vertical face.  (mx, my): unit vector from the ball to the face (along x or y).  Contact slip of a rigid sphere:
    along the face vt + wz, vertical wx my - wy mx; friction impulse at most mu_w times the normal one, at most what stops the slip (2/7)."""
    x, y, vx, vy, wx, wy, wz, l, d = s; vn = vx * mx + vy * my; vt = vy * mx - vx * my; e = jnp.clip(e0 + d - th["beta"] * jnp.maximum(vn, 0.0), 0.05, 0.99)
    if slip:
        st, sz = vt + wz, wx * my - wy * mx; ss, nz = _norm(st, sz); lim = th["mu_w"] * (1.0 + e) * jnp.maximum(vn, 0.0)
        f = jnp.where(lim < ss * (2.0 / 7.0), lim / jnp.where(nz, ss, 1.0), 2.0 / 7.0); jt, jz = -f * st, -f * sz
        vt = vt + jt; wx, wy, wz = wx + 2.5 * jz * my, wy - 2.5 * jz * mx, wz + 2.5 * jt
    else: vt = vt * th["c_t"]
    return x, y, -e * vn * mx - vt * my, -e * vn * my + vt * mx, wx, wy, wz, l, d


def _sel(m, a, b): return tuple(p if p is q else jnp.where(m, p, q) for p, q in zip(a, b))
def _move(s, t): return (s[0] + s[2] * t, s[1] + s[3] * t, *s[2:])


def _step(s, h, th, geo, slip):
    """Motion for one time step h (<= ~20 ms), at most one impact per wall axis and one on the box.  s: tuple of 9 numbers.  Returns (state, hit)."""
    L, cx, cy, hx, hy, box = geo; ox, oy = s[:2]; s = _free(s, h, th, slip); hit = jnp.zeros((), bool); sgn = lambda b: jnp.where(b, 1.0, -1.0)
    for a in (0, 1):                                       # arena walls
        sig = sgn(s[a] >= 0); vo = s[2 + a] * sig; over = s[a] * sig - L; m = (over > 0) & (vo > 0)
        tau = jnp.where(m, over / jnp.where(m, vo, 1.0), 0.0)
        s = _sel(m, _move(_impact(_move(s, -tau), *((sig, 0.0) if a == 0 else (0.0, sig)), th["e_wall"], th, slip), tau), s); hit = hit | m
    # box of the arm base (grown by the ball radius): enter from outside at the fraction t of the step, or leave through the nearest face
    x, y = s[:2]; ins = (jnp.abs(ox - cx) < hx) & (jnp.abs(oy - cy) < hy); T = []
    for o, q, c, H in ((ox, x, cx, hx), (oy, y, cy, hy)):
        dd = q - o; dd = jnp.where(jnp.abs(dd) < 1e-12, 1e-12, dd); p, q = (c - H - o) / dd, (c + H - o) / dd; T += [jnp.minimum(p, q), jnp.maximum(p, q)]
    t = jnp.maximum(T[0], T[2]); go = box & ~ins & (t > 0) & (t < 1) & (t < jnp.minimum(T[1], T[3])); px, py = hx - jnp.abs(x - cx), hy - jnp.abs(y - cy); inn = box & ins & (px > 0) & (py > 0)
    ax = jnp.where(ins, px <= py, T[0] >= T[2]); sx, sy = sgn(jnp.where(ins, x, ox) >= cx), sgn(jnp.where(ins, y, oy) >= cy)      # face: axis x or y, side
    mx, my = jnp.where(ax, -sx, 0.0), jnp.where(ax, 0.0, -sy); q = _impact(s, mx, my, th["e_arm"], th, slip); back = s[2] * mx + s[3] * my > 0; t = jnp.where(go, t, 0.0)
    r = (ox + t * (x - ox) + q[2] * (1.0 - t) * h, oy + t * (y - oy) + q[3] * (1.0 - t) * h, *q[2:]); u = _sel(back, q, s)
    u = (jnp.where(ax, cx + sx * hx, u[0]), jnp.where(ax, u[1], cy + sy * hy), *u[2:]); return _sel(go, r, _sel(inn, u, s)), hit | go | (inn & back)


def step(s, h, th, geo, slip):
    """_step for a state vector."""
    e, hit = _step(tuple(s[i] for i in range(NX)), h, th, geo, slip); return jnp.stack(e), hit


def _predict(S, P, dt, th, geo, slip, nsub):
    h = dt / nsub
    for _ in range(nsub):
        F, (Sn, hit) = jax.jacfwd(lambda z: (lambda o: (o[0], o))(step(z, h, th, geo, slip)), has_aux=True)(S)
        q, qw, z = th["q"], th["q_w"] if slip else 0.0, jnp.zeros(()); vb = jnp.where(hit, _norm(S[2], S[3])[0], 0.0); b = (th["sig_b"] * vb) ** 2
        w = (th["sig_w"] * vb) ** 2 if slip else z
        Pn = F @ P @ F.T; Pn = Pn + jnp.diag(jnp.stack([z + q * h ** 3 / 3] * 2 + [q * h + b] * 2 + [qw * h + w] * 2 + [w, th["q_mu"] * h + z, jnp.where(hit, th["q_E"], 0.0)]))
        c = q * h * h / 2; Pn = Pn.at[0, 2].add(c).at[2, 0].add(c).at[1, 3].add(c).at[3, 1].add(c); S, P = Sn, Pn
    return S, P


def _update(S, P, z, R):
    a, b, c = P[0, 0] + R, P[0, 1], P[1, 1] + R; D = a * c - b * b; K = P[:, :2] @ (jnp.array([[c, -b], [-b, a]]) / D)
    S = S + K @ (z - S[:2]); S = S.at[7].set(jnp.clip(S[7], -4.0, 1.5)).at[8].set(jnp.clip(S[8], -0.45, 0.3))
    I = jnp.eye(NX).at[:, :2].add(-K); P = I @ P @ I.T + R * K @ K.T; return S, 0.5 * (P + P.T)


def _start(z1, z2, dt, th, slip):
    """State and covariance from the first two detections; the spin starts as (1 - s_m) of rolling, with spread s0 |v|."""
    R = th["sigma"] ** 2; v = (z2 - z1) / dt; I = jnp.eye(2); A = jnp.array([[0.0, -1.0], [1.0, 0.0]]); P = jnp.zeros((NX, NX)); Pv = (2 * R / dt ** 2 + 0.05 ** 2) * I
    P = P.at[:2, :2].set(R * I).at[:2, 2:4].set(R / dt * I).at[2:4, :2].set(R / dt * I).at[2:4, 2:4].set(Pv).at[7, 7].set(th["s_l"] ** 2).at[8, 8].set(th["s_E"] ** 2)
    w = jnp.zeros(3)
    if slip:
        B = (1.0 - th["s_m"]) * A; w = w.at[:2].set(B @ v); sp = _norm(v[0], v[1])[0]
        P = P.at[4:6, 2:4].set(B @ Pv).at[2:4, 4:6].set((B @ Pv).T).at[4:6, :2].set(R / dt * B).at[:2, 4:6].set(R / dt * B.T)
        P = P.at[4:6, 4:6].set(B @ Pv @ B.T + (th["s0"] * sp + 0.02) ** 2 * I).at[6, 6].set(0.05 ** 2)
    return jnp.concatenate([z2, v, w, jnp.stack([jnp.log(th["a0"]), jnp.zeros(())])]), P


def forecast(S, tau, th, geo, slip, hs):
    """(x, y, vx, vy) at tau + H for every horizon of hs = ((H, steps since the horizon before), ...), in one pass.  Shape (4, horizons)."""
    dt, last = [], None
    for H, n in hs: dt.append(jnp.full(n, ((tau + H) if last is None else H - last) / n)); last = H
    path = jax.lax.scan(lambda s, h: (lambda e: (e, e[:4]))(_step(s, h, th, geo, slip)[0]), tuple(S[i] for i in range(NX)), jnp.concatenate(dt))[1]
    return jnp.stack(path)[:, np.cumsum([n for _, n in hs]) - 1]


def _track(th, S0, P0, b, geo, slip, nsub, hs):
    """One track = several launches end to end, in blocks of EVERY frames.  Frames with run=False put the state back to the start state of their
    launch (S0, P0, one per block), so nothing passes from one launch to the next.  Returns the squared forecast errors (blocks, horizons)."""
    R = th["sigma"] ** 2

    def block(c, x):
        def frame(c, f):
            S, P = c; Sp, Pp = _predict(S, P, f["dt"], th, geo, slip, nsub); Su, Pu = _update(Sp, Pp, f["z"], R)
            S1, P1 = jnp.where(f["use"], Su, Sp), jnp.where(f["use"], Pu, Pp); S1, P1 = jnp.where(f["run"], S1, x["S0"]), jnp.where(f["run"], P1, x["P0"]); return (S1, P1), S1

        c, S = jax.lax.scan(frame, c, x["f"]); f = forecast(S[0], x["tau"], th, geo, slip, hs)      # forecast made at the first frame of a block
        return c, jnp.where(x["ok"], (f[0] - x["tg"][:, 0]) ** 2 + (f[1] - x["tg"][:, 1]) ** 2, 0.0)

    return jax.lax.scan(jax.checkpoint(block), (S0[0], P0[0]), dict(b, S0=S0, P0=P0))[1]


def _rms(th, D, geo, slip, nsub, hs):
    S0, P0 = jax.vmap(lambda a, b, t: _start(a, b, t, th, slip))(D["z1"], D["z2"], D["dt12"]); i = D["lid"]; n = D["n"]
    e = jax.vmap(lambda S, P, b: _track(th, S, P, b, geo, slip, nsub, hs))(S0[i], P0[i], D["b"])
    e = jax.ops.segment_sum(e.reshape(-1, len(hs)), i.reshape(-1), num_segments=len(D["dt12"])); g = n > 0
    return jnp.where(g, jnp.sqrt(jnp.where(g, e, 1.0) / jnp.where(g, n, 1)), 0.0)


@partial(jax.jit, static_argnames=("slip", "nsub", "hs"))
def launch_rms(th, D, geo, slip, nsub, hs):
    """RMS forecast error of every launch (m), shape (launches, horizons); 0 where nothing is scored (D["n"] == 0)."""
    return _rms(th, D, geo, slip, nsub, hs)


def to_vec(th): return np.array([math.log(th[n]) if SPEC[n][0] and th[n] > 0 else th[n] for n in NAMES])
def to_params(vec, on): return {n: jnp.where(on[i], jnp.exp(vec[i]) if SPEC[n][0] else vec[i], 0.0) for i, n in enumerate(NAMES)}


@partial(jax.jit, static_argnames=("slip", "nsub", "hs"))
def rms_many(V, on, D, geo, slip, nsub, hs):
    """launch_rms for several filters of one law at once.  V, on: (filters, numbers); `on` False switches a number off (0).  (filters, launches, horizons)"""
    return jax.vmap(lambda v, o: _rms(to_params(v, o), D, geo, slip, nsub, hs))(V, on)


@partial(jax.jit, static_argnames=("slip", "nsub", "hs"))
def loss_grad(V, on, D, geo, slip, nsub, hs):
    """For several filters of one law at once: mean over launches of the first horizon's RMS, and its gradient with respect to the numbers
    (log scale where SPEC says so).  Shapes (filters,), (filters, numbers)."""
    g = D["n"][:, 0] > 0
    def f(v, o): return jnp.where(g, _rms(to_params(v, o), D, geo, slip, nsub, hs)[:, 0], 0.0).sum() / g.sum()
    return jax.vmap(jax.value_and_grad(f))(V, on)


def horizons(hs):
    """((H, number of ~10 ms forecast steps since the horizon before), ...) for increasing horizons in seconds."""
    return tuple((float(h), int(math.ceil((h - g) / 0.01 - 1e-9))) for g, h in zip((0.0, *hs[:-1]), hs))


def make_data(recs, hs, prepare, tracks=64, blocks=0):
    """Launch records (dataset.apply_condition) -> one packed batch.  Targets and scored frames come from `prepare`
    (estimators.ekf_mu_batch.prepare), i.e. the definition used for all earlier results: every 6th frame, at least 0.1 s after the first
    detection, true speed >= 0.05 m/s.  Bit-identical repeated detections are not used as measurements (as in the earlier filters).
    Launches are cut after their last scored frame and packed end to end into `tracks` tracks; `blocks` pads all tracks to a given length."""
    A = [prepare(recs, horizon=h) for h in hs]; t, Z, V, ta = A[0]["t"], A[0]["Z"], A[0]["V"].copy(), A[0]["ta"]; B, T = V.shape; K = np.arange(T)
    for b in range(B):
        last = np.full(2, np.nan)
        for k in np.flatnonzero(V[b]):
            if np.array_equal(Z[b, k], last): V[b, k] = False
            else: last = Z[b, k]
    two = V.sum(1) > 1; k1 = np.array([np.flatnonzero(v)[0] if q else 0 for v, q in zip(V, two)]); k2 = np.array([np.flatnonzero(v)[1] if q else T for v, q in zip(V, two)])
    ok = np.stack([a["ok"] for a in A], -1) & ((K[None] >= k2[:, None]) & (t[None] - t[k1][:, None] >= WARM) & (K % EVERY == 0)[None])[..., None]
    tg = np.stack([a["target"] for a in A], -2); need = np.array([np.flatnonzero(o.any(-1))[-1] // EVERY + 1 if o.any() else 0 for o in ok])
    fill, place = np.zeros(tracks, int), {}
    for b in np.argsort(-need, kind="stable"):             # longest first, always into the emptiest track
        if need[b]: m = int(fill.argmin()); place[b] = (m, fill[m]); fill[m] += need[b]
    N = max(int(fill.max()), blocks); f = lambda *s, d=float: np.zeros((tracks, N) + s, d)
    out = dict(f=dict(z=f(EVERY, 2), use=f(EVERY, d=bool), run=f(EVERY, d=bool), dt=np.full((tracks, N, EVERY), 1 / 60)), ok=f(len(hs), d=bool), tg=f(len(hs), 2), tau=f())
    lid = np.zeros((tracks, N), int); dt = np.diff(t, prepend=t[0]); c = lambda a, b, n: a[b, :n * EVERY].reshape(n, EVERY, *a.shape[2:])
    for b, (m, s) in place.items():
        n = need[b]; w = (m, slice(s, s + n)); lid[w] = b; F = out["f"]; F["z"][w] = c(Z, b, n); F["use"][w] = c(V, b, n); F["run"][w] = (K[:n * EVERY] > k2[b]).reshape(n, EVERY)
        F["dt"][w] = dt[:n * EVERY].reshape(n, EVERY); k = K[:n] * EVERY; out["ok"][w] = ok[b, k]; out["tg"][w] = tg[b, k]; out["tau"][w] = (ta - t)[k]
    i = np.arange(B); k2 = np.minimum(k2, T - 1)
    return dict(z1=Z[i, k1], z2=Z[i, k2], dt12=np.where(two, t[k2] - t[k1], 1 / 60), n=ok.sum(1), lid=lid, b=out), fill


def geometry(L, obs):
    """Wall limit of the ball centre and arm box (cx, cy, hx, hy), or obs=None for an arena without arm."""
    return (float(L), *(map(float, obs) if obs is not None else (0.0, 0.0, 0.1, 0.1)), jnp.asarray(obs is not None))
