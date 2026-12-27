"""Phase 2.1 (2026-12-23): OKF state-MSE criterion (Greenberg et al., NeurIPS 2023, arXiv 2310.00675) for the batch ekf-mu.

Reimplementation of Greenberg's criterion on our EKF, not a new method.  estimators/ekf_mu_batch.py is frozen and NOT
modified: run_state_mse() repeats its predict/update loop line for line (same _propagate, Q, StaleGuard, Joseph update,
init) and only adds the state error.  Equality of the filter path is checked by test_same_as_batch() (NLL identical).

Criterion = mean over frames of the squared error of the state (x, y, vx, vy) against the simulator truth at the frame
time t[k], unweighted SI units, as Greenberg (plain state MSE).  log mu is excluded (no true value under mismatch physics).
  variant "filtered": state after the update of frame k (Greenberg Alg. 2)
  variant "onestep":  state after the predict, before the update of frame k (their one-step-prediction line swap)
Frames scored: launch ready, >= warmup after its first measurement, t[k] inside the physics record.  Every frame is
scored (not every 6th), as in Greenberg.  Returned objective = sqrt(mean over launches of the launch-mean squared error),
i.e. a launch-weighted state RMS, so the TOL in step_1c has a fixed meaning in metres."""
import math
import numpy as np
from estimators import ekf_mu_batch as eb

NX = eb.NX


def add_truth(data, recs):
    """Add true state at the frame times: X (B, T, 4) and okX (B, T) = t[k] inside the physics record."""
    t = data["t"]
    B, T = data["V"].shape
    X = np.zeros((B, T, 4)); ok = np.zeros((B, T), bool)
    for b, r in enumerate(recs):
        tp, pp, vp = r["t_phys"], r["pos"], r["vel"]
        for j, a in enumerate((pp[:, 0], pp[:, 1], vp[:, 0], vp[:, 1])):
            X[b, :, j] = np.interp(t, tp, a)
        ok[b] = (t >= tp[0]) & (t <= tp[-1])
    data["X"], data["okX"] = X, ok
    return data


def run_state_mse(data, p, L, obs, variant, max_h=0.005, warmup=0.1):
    """Same filter as eb.run; returns (nll (B,), n_upd (B,), se_sum (B,), n_se (B,))."""
    assert variant in ("filtered", "onestep")
    t, Z, V = data["t"], data["Z"], data["V"]
    B, T = V.shape
    E, R = p["E"], p["sigma"] ** 2
    P0 = np.diag([R, R, p["sigma_v0"] ** 2, p["sigma_v0"] ** 2, p["s_l"] ** 2])
    S = np.zeros((B, NX)); P = np.tile(P0, (B, 1, 1))
    ready = np.zeros(B, bool); first_t = np.full(B, np.nan)
    last = np.full((B, 2), np.nan)
    nll = np.zeros(B); n_upd = np.zeros(B, int)
    se = np.zeros(B); nse = np.zeros(B, int)
    I = np.eye(NX)

    def score(k):
        ev = ready & (t[k] - first_t >= warmup) & data["okX"][:, k]
        if ev.any():
            d = S[ev, :4] - data["X"][ev, k]
            se[ev] += np.einsum("bi,bi->b", d, d); nse[ev] += 1

    for k in range(T):
        z, val = Z[:, k], V[:, k].copy()
        same = val & np.all(z == last, axis=1)
        last = np.where(val[:, None], z, last)
        val &= ~same
        if k > 0 and ready.any():
            dt = t[k] - t[k - 1]
            n = max(1, math.ceil(dt / max_h - 1e-9)); h = dt / n
            Q = np.zeros((NX, NX))
            for i in (0, 1):
                Q[i, i] = p["q"] * h ** 3 / 3; Q[i, i + 2] = Q[i + 2, i] = p["q"] * h ** 2 / 2; Q[i + 2, i + 2] = p["q"] * h
            Q[4, 4] = p["q_mu"] * h
            for _ in range(n):
                Sn, F = eb._propagate(S, h, E, L, obs)
                Pn = F @ P @ F.transpose(0, 2, 1) + Q
                if p["sigma_E"] > 0:
                    for a in (2, 3):
                        flip = Sn[:, a] * S[:, a] < 0
                        Pn[:, a, a] += np.where(flip, (p["sigma_E"] * np.abs(S[:, a])) ** 2, 0.0)
                S = np.where(ready[:, None], Sn, S); P = np.where(ready[:, None, None], Pn, P)
        if variant == "onestep":
            score(k)
        upd = val & ready
        init = val & ~ready
        if upd.any():
            y = z - S[:, :2]
            a_, b_, d_ = P[:, 0, 0] + R, P[:, 0, 1], P[:, 1, 1] + R
            det = a_ * d_ - b_ * b_
            Si = np.stack([np.stack([d_, -b_], 1), np.stack([-b_, a_], 1)], 1) / det[:, None, None]
            m = np.einsum("bi,bij,bj->b", y, Si, y)
            nll += np.where(upd, np.log(np.where(upd, det, 1.0)) + m, 0.0)
            n_upd += upd
            K = P[:, :, :2] @ Si
            Sn = S + np.einsum("bij,bj->bi", K, np.where(upd[:, None], y, 0.0))
            IKH = np.tile(I, (B, 1, 1)); IKH[:, :, :2] -= K
            Pn = IKH @ P @ IKH.transpose(0, 2, 1) + R * K @ K.transpose(0, 2, 1)
            Pn = 0.5 * (Pn + Pn.transpose(0, 2, 1))
            S = np.where(upd[:, None], Sn, S); P = np.where(upd[:, None, None], Pn, P)
        if init.any():
            S[init] = np.column_stack([z[init], np.zeros((init.sum(), 2)), np.full(init.sum(), math.log(p["mu0"]))])
            P[init] = P0
            ready |= init
            first_t[init] = t[k]
        if variant == "filtered":
            score(k)
    return nll, n_upd, se, nse


def objective(data, p, L, obs, variant):
    _, _, se, nse = run_state_mse(data, p, L, obs, variant)
    m = nse > 0
    return float(math.sqrt(np.mean(se[m] / nse[m]))) if m.any() else float("nan")


def test_same_as_batch(data, p, L, obs):
    """Filter path must equal the frozen eb.run: NLL and update counts bit-identical for both variants."""
    nll0, n0, _ = eb.run(data, p, L, obs)
    for v in ("filtered", "onestep"):
        nll1, n1, _, _ = run_state_mse(data, p, L, obs, v)
        assert np.array_equal(n0, n1) and np.array_equal(nll0, nll1), f"{v}: filter differs from ekf_mu_batch.run"
    return True
