#!/usr/bin/env python3
"""Step 4: residual learner = a learned filter of step 3 plus a small recurrent network that corrects its forecasts.

The filter (constants from step_10b_learn.py, start with the lowest training error) runs at 60 Hz.  Ten times per second, at the scored frames, a GRU
reads the filter state, the mean innovation since the last reading, the uncertainty, the distances to walls and arm, and the filter's own forecasts, and
adds a correction to the forecasts at 0.2 / 0.5 / 1.0 s.  The correction starts at zero, so training starts at the filter itself.
Training: 350 launches; loss = mean over launches of the RMS error per horizon, divided by the filter's own error; Adam, batches of 32 launches, 80 epochs
with a step size that falls from 0.006 to 0.0001 (cosine); the epoch with the lowest 0.5 s validation error is kept (as for KalmanNet).  The step size was
chosen on validation launches of C (rolling filter, ideal / all_real): 0.001 constant 33.3 / -, 0.003 falling 32.5 / 46.8, 0.006 falling 30.9 / 45.5 mm.  Advantages that the filters do NOT get: mirrored
and swapped launches (8 versions, arm box moved with them) and 3 draws of the camera noise per launch.
  python3 experiments/step_11f_residual.py --sets B,C,A --conds ... --bases roll+mu,slip+mu --seeds 3
  --few 25|50|100: only this many training launches (step 5): the same 5 random subsets and the filters learned on them (step_13b_learn_variants.py),
  the same number of training steps; "seed" is then the subset.  The 75 validation launches are still used to pick the epoch (a help for the network).
Output: outputs/step4_residual/<set>_<condition>_<base>_s<seed>.pt (net, filter numbers, normalisation, validation error, history); --few: ..._n<few>_s<subset>.pt"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import argparse, ctypes, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
import step_10b_learn as L
K = L.K; torch.set_num_threads(1); OUT = root / "outputs" / "step4_residual"; BOX = (-0.041, 0.0, 0.143, 0.125); H = np.array(L.HS3); VERBOSE = False; NV, NF = 7, 24        # 7 vectors, 24 numbers per reading


def records(s, cond, ids, draw=0): return [L.apply_condition(L.CAM, np.load(root / "outputs" / L.SETS[s] / f"launch_{i:04d}.npz"), L.CONDITIONS[cond], 1000 + 20000 * draw + i) for i in ids]


def pick(s, cond, f):
    """Learned filter: the start with the lowest training error."""
    return min((json.loads(p.read_text()) for p in sorted((root / "outputs" / "step3" / f"{s}_{cond}").glob(f"{f}_s?.json"))), key=lambda r: r["train_error"])


def trace(numbers, slip, recs, D, box=BOX):
    """Readings X (blocks, 24) and filter forecasts F (blocks, 3, 2) at the frames 0, 6, 12, ... of all launches, in the order of D (slipkf.make_data)."""
    kf = K.SlipKF(numbers, slip, obs=box); X, F = [], []
    for l, r in enumerate(recs):
        kf.reset(); t, Z, V, n, q = r["t_capture"], r["xy"], r["valid"], int(D["nb"][l]), D["off"][l] // 6; acc, cnt, seen, old = np.zeros(2), 0, 0.0, None
        for k in range(6 * n - 5 if n else 0):
            new = bool(V[k]) and not (old is not None and Z[k, 0] == old[0] and Z[k, 1] == old[1])
            if new: old = Z[k].copy(); seen = t[k]
            if new and kf._on: p = kf.forecast(t[k] - kf.t); acc += Z[k] - np.array(p[:2]); cnt += 1
            kf.update(float(t[k]), Z[k], bool(V[k]))
            if k % 6: continue
            x, f = np.zeros(NF), np.zeros((3, 2))
            if kf._on:
                S, P = kf._S, kf._P; m = S.copy(); v = S[2:4]
                for j, (h, n10) in enumerate(((D["tau"][q + k // 6] + 0.2, 20), (0.3, 30), (0.5, 50))): K._core.slipkf_move(K._p(m), ctypes.c_double(h), n10, K._p(kf.th), K._p(kf.geo), kf.slip); f[j] = m[:2]        # steps as in the batch code
                u = (v[0] - S[5], v[1] + S[4]) if slip else (0.0, 0.0); b = np.abs(S[0] - box[0]) - box[2], np.abs(S[1] - box[1]) - box[3]                                  # u: velocity of the contact point (0 = rolling)
                x[:] = [*S[:2], *v, *u, *(acc / max(cnt, 1)), *(f - S[:2]).ravel(), S[6] if slip else 0.0, *b, math.hypot(*v), S[7], cnt / 6, t[k] - seen, math.sqrt(P[0, 0] + P[1, 1]), math.sqrt(P[2, 2] + P[3, 3]), 1.22 - max(abs(S[0]), abs(S[1]))]
            X.append(x); F.append(f); acc[:] = 0; cnt = 0
    return np.array(X), np.array(F)


def turn(X, R, sx, sy, sw):
    """Mirror / swap of the readings (B, T, 24) and of the vectors R (B, T, 3, 2); sx, sy = +-1 and sw = 0 / 1 per launch, shape (B, 1, 1)."""
    s = torch.stack([sx, sy], -1); vec = lambda a: torch.where(sw[..., None] > 0, a.flip(-1), a) * s                          # swap first, then mirror
    A = vec(X[..., :2 * NV].unflatten(-1, (NV, 2))).flatten(-2); spin = X[..., 14:15] * sx * sy * (1 - 2 * sw); return torch.cat([A, spin, torch.where(sw > 0, X[..., 15:17].flip(-1), X[..., 15:17]), X[..., 17:]], -1), vec(R)


class Net(nn.Module):
    def __init__(self, scale, hidden=64):
        super().__init__(); self.gru = nn.GRU(NF, hidden, batch_first=True); self.head = nn.Sequential(nn.Linear(hidden + NF, 64), nn.ReLU(), nn.Linear(64, 6)); nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))                  # typical filter error per horizon (m)

    def forward(self, x): return self.head(torch.cat([self.gru(x)[0], x], -1)).unflatten(-1, (3, 2)) * self.scale[:, None]


def normal(X):
    """Mean and spread per reading; the same for x and y, no mean for numbers that change their sign in a mirror."""
    m, s = X.mean(0), X.std(0) + 1e-6; m[:15] = 0; s[:15] = np.sqrt((X[:, :15] ** 2).mean(0)) + 1e-6; i = np.arange(NV) * 2; s[i] = s[i + 1] = np.sqrt((s[i] ** 2 + s[i + 1] ** 2) / 2); m[15:17] = m[15:17].mean(); s[15:17] = s[15:17].mean(); return m, s


def pad(a, D, width=100):
    """Flat blocks -> (launches, width, ...); a recording of 10 s has at most 100 readings."""
    out = np.zeros((D["n"], width, *a.shape[1:]), np.float32)
    for l in range(D["n"]): n, q = int(D["nb"][l]), D["off"][l] // 6; out[l, :n] = a[q:q + n]
    return torch.from_numpy(out)


def rms(E2, ok): n = ok.sum(1); has = n > 0; return torch.sqrt((E2 * ok).sum(1) / n.clamp(min=1) + 1e-12), has                      # (launches, 3)


def train(s, cond, base, seeds, hidden=64, lr=6e-3, wd=1e-4, epochs=80, draws=3, log=print, few=None, subset=0):
    f = json.loads((root / "outputs" / "step6_learn" / f"n{few}" / f"{s}_{cond}" / f"{base}_s{subset}.json").read_text()) if few else pick(s, cond, base); tag = f"_n{few}" if few else ""
    ids = [int(i) for i in np.random.default_rng([L.SEED, 9, subset]).permutation(L.SPLIT["train"])[:few]] if few else L.SPLIT["train"]; epochs = round(epochs * 11 / math.ceil(len(ids) / 32)); assert not few or len(ids) == few
    slip = L.FILTERS[base][0]; num = f["numbers"]; t0 = time.time(); draws = 1 if cond == "ideal" else draws; S = []
    for part, d in [("train", d) for d in range(draws)] + [("val", 0)]:
        R = records(s, cond, ids if part == "train" else L.SPLIT[part], d); D = K.make_data(R, L.HS3, L.prepare); X, F = trace(num, slip, R, D); S.append((D, X, F))
        if part == "val" or d == 0:                       # the traced filter must be the filter of step 3
            e2 = ((F - D["tg"]) ** 2).sum(-1) * D["ok"]; e = np.array([np.sqrt(e2[o // 6:o // 6 + n].sum(0) / np.maximum(c, 1)) for o, n, c in zip(D["off"], D["nb"], D["count"])]); w = np.nanmax(np.abs(np.where(D["count"] > 0, e, np.nan) - K.launch_rms(num, D, L.GEO, slip))); assert w < 1e-9, f"traced filter differs from the batch filter by {w} m"
    m, sd = normal(np.concatenate([x[1] for x in S[:-1]])); T = [(pad((X - m) / sd, D), pad(D["tg"] - F, D), pad(D["ok"].astype(np.float32), D)) for D, X, F in S]; Xv, Rv, Ov = T[-1]; XT, RT, OT = (torch.stack([t[j] for t in T[:-1]]) for j in range(3))
    e0, has = rms((T[0][1] ** 2).sum(-1), T[0][2]); scale = np.array([float(e0[:, j][has[:, j]].mean()) for j in range(3)]); ev, hv = rms((Rv ** 2).sum(-1), Ov); base_val = [1000 * float(ev[:, j][hv[:, j]].mean()) for j in range(3)]; log(f"[{s} {cond} {base}] filter: val h0.5 {base_val[1]:.1f} mm; readings {time.time() - t0:.0f} s", flush=True); sc = torch.tensor(scale, dtype=torch.float32)
    for seed in [subset] if few else range(seeds):
        p = OUT / f"{s}_{cond}_{base}{tag}_s{seed}.pt"
        if p.exists(): log(f"  exists: {p.name}", flush=True); continue
        t1 = time.time(); torch.manual_seed(seed); g = np.random.default_rng([seed, 11]); net = Net(scale, hidden); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd); best = (base_val[1], 0, {k: v.clone() for k, v in net.state_dict().items()}, base_val); hist = [base_val[1]]; n = len(T[0][0])
        for ep in range(1, epochs + 1):
            for z in opt.param_groups: z["lr"] = lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (ep - 1) / epochs)))
            for i in np.array_split(g.permutation(n), math.ceil(n / 32)):
                d, i = torch.from_numpy(g.integers(0, draws, len(i))), torch.from_numpy(i); X, R, O = XT[d, i], RT[d, i], OT[d, i]; w = int(O.any(-1).any(0).nonzero()[-1]) + 1; X, R, O = X[:, :w], R[:, :w], O[:, :w]; sg = lambda: torch.from_numpy(g.choice([-1.0, 1.0], (len(i), 1, 1)).astype(np.float32)); X, R = turn(X, R, sg(), sg(), torch.from_numpy(g.integers(0, 2, (len(i), 1, 1)).astype(np.float32)))
                e, h = rms(((net(X) - R) ** 2).sum(-1), O); loss = sum((e[:, j][h[:, j]]).mean() / sc[j] for j in range(3)) / 3; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            with torch.no_grad(): e, h = rms(((net(Xv) - Rv) ** 2).sum(-1), Ov); v = [1000 * float(e[:, j][h[:, j]].mean()) for j in range(3)]
            hist.append(v[1])
            if VERBOSE and ep % 10 == 0: log(f"    epoch {ep}: training loss {float(loss):.3f}, val h0.5 {v[1]:.1f} mm, {time.time() - t1:.0f} s", flush=True)
            if v[1] < best[0] - 1e-3: best = (v[1], ep, {k: x.clone() for k, x in net.state_dict().items()}, v)
        OUT.mkdir(parents=True, exist_ok=True); torch.save(dict(net=best[2], numbers=num, slip=slip, base=base, set=s, cond=cond, seed=seed, mean=m, sd=sd, scale=scale, hidden=hidden, val_mm=best[3], base_val_mm=base_val, best_epoch=best[1], history=hist), p.with_suffix(".tmp")); os.replace(p.with_suffix(".tmp"), p)
        log(f"  seed {seed}: val h0.5 {base_val[1]:.1f} -> {best[0]:.1f} mm (h0.2 {base_val[0]:.1f} -> {best[3][0]:.1f}, h1.0 {base_val[2]:.1f} -> {best[3][2]:.1f}), best epoch {best[1]} of {len(hist) - 1}, {time.time() - t1:.0f} s", flush=True)


def predict(path, recs, D):
    """Forecast positions (blocks, 3, 2) of the residual learner, and of its filter alone."""
    c = torch.load(path, weights_only=False); net = Net(c["scale"], c["hidden"]); net.load_state_dict(c["net"]); X, F = trace(c["numbers"], c["slip"], recs, D)
    with torch.no_grad(): Y = net(pad((X - c["mean"]) / c["sd"], D)).numpy().astype(float)
    return F + np.concatenate([Y[l, :int(D["nb"][l])] for l in range(D["n"])]), F


class Online:
    """The residual learner picture by picture, with the interface of the filters.  The network was trained with one reading every 6th picture.  Here six copies of its
    memory take turns, so there is a fresh correction at every picture, and every copy sees what it saw in the training.  Between the trained horizons
    (0.2 / 0.5 / 1.0 s) the correction is a straight line, 0 at the arrival time; after 1 s it stays constant."""
    def __init__(self, path, delay=0.0):
        self.c = c = torch.load(path, weights_only=False); self.net = Net(c["scale"], c["hidden"]).eval(); self.net.load_state_dict(c["net"]); self.kf = K.SlipKF(c["numbers"], c["slip"], obs=BOX); self.delay = delay; self.reset()

    def reset(self): self.kf.reset(); self.k = 0; self.mem = [None] * 6; self.acc = [(np.zeros(2), 0) for _ in range(6)]; self.old = None; self.seen = 0.0; self.fix = np.zeros((4, 2))

    ready = property(lambda self: self.kf.ready); t = property(lambda self: self.kf.t)

    @torch.no_grad()
    def update(self, t, xy, valid):
        kf, c = self.kf, self.c; new = bool(valid) and not (self.old is not None and xy[0] == self.old[0] and xy[1] == self.old[1])
        if new: self.old = np.array(xy, float); self.seen = t
        if new and kf._on: d = self.old - np.array(kf.forecast(t - kf.t)[:2]); self.acc = [(a + d, n + 1) for a, n in self.acc]
        kf.update(t, xy, valid); j = self.k % 6; self.k += 1; x = np.zeros(NF); box = BOX
        if kf._on:
            S, P = kf._S, kf._P; m = S.copy(); v = S[2:4]; f = np.zeros((3, 2)); acc, cnt = self.acc[j]
            for i, (h, n10) in enumerate(((self.delay + 0.2, 20), (0.3, 30), (0.5, 50))): K._core.slipkf_move(K._p(m), ctypes.c_double(h), n10, K._p(kf.th), K._p(kf.geo), kf.slip); f[i] = m[:2]
            u = (v[0] - S[5], v[1] + S[4]) if kf.slip else (0.0, 0.0); b = np.abs(S[0] - box[0]) - box[2], np.abs(S[1] - box[1]) - box[3]
            x[:] = [*S[:2], *v, *u, *(acc / max(cnt, 1)), *(f - S[:2]).ravel(), S[6] if kf.slip else 0.0, *b, math.hypot(*v), S[7], cnt / 6, t - self.seen, math.sqrt(P[0, 0] + P[1, 1]), math.sqrt(P[2, 2] + P[3, 3]), 1.22 - max(abs(S[0]), abs(S[1]))]
        z = torch.from_numpy(((x - c["mean"]) / c["sd"]).astype(np.float32))[None, None]; o, self.mem[j] = self.net.gru(z, self.mem[j]); self.fix[1:] = (self.net.head(torch.cat([o, z], -1)).view(3, 2) * self.net.scale[:, None]).numpy(); self.acc[j] = (np.zeros(2), 0)

    def forecast(self, dt):
        g = lambda h: np.array([np.interp(h, (0.0, *H), self.fix[:, i]) for i in (0, 1)]); h = dt - self.delay; p = self.kf.forecast(dt); a, b = g(h), g(h + 0.01); return p[0] + a[0], p[1] + a[1], p[2] + (b[0] - a[0]) / 0.01, p[3] + (b[1] - a[1]) / 0.01


def check_online():
    """Online class against the batch forecasts at the scored pictures."""
    for cond in ("all_real", "dropout_silent_noisy"):
        for base in ("roll+mu", "slip+mu"):
            p = OUT / f"B_{cond}_{base}_s0.pt"
            if not p.exists(): continue
            recs = records("C", cond, L.SPLIT["val"][20:28]); D = K.make_data(recs, L.HS3, L.prepare); F, F0 = predict(p, recs, D); e = Online(p, float(D["tau"][0])); w, wf, ms = 0.0, 0.0, 0.0; n = 0
            for l, r in enumerate(recs):
                e.reset(); q = D["off"][l] // 6
                for k in range(6 * int(D["nb"][l]) - 5):
                    t0 = time.perf_counter(); e.update(float(r["t_capture"][k]), r["xy"][k], bool(r["valid"][k])); ms += time.perf_counter() - t0; n += 1
                    if k % 6 == 0 and D["ok"][q + k // 6].any(): i = q + k // 6; g = D["ok"][i] > 0; f = np.array([e.kf.forecast(D["tau"][i] + h)[:2] for h in L.HS3]); w = max(w, np.abs(e.fix[1:] - (F - F0)[i])[g].max()); wf = max(wf, np.abs(f - F0[i])[g].max())
            print(f"  {cond} {base}: largest difference online - batch: correction {1000 * w:.1e} mm, forecast of the filter itself {1000 * wf:.1e} mm (other time steps); {1000 * ms / n:.2f} ms per picture", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", default="B,C,A"); ap.add_argument("--conds", default=",".join(L.CONDS)); ap.add_argument("--bases", default="roll+mu,slip+mu"); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--hidden", type=int, default=64); ap.add_argument("--lr", type=float, default=6e-3); ap.add_argument("--wd", type=float, default=1e-4); ap.add_argument("--out", default=""); ap.add_argument("--few", type=int, default=0); ap.add_argument("--verbose", action="store_true"); ap.add_argument("--check", action="store_true"); a = ap.parse_args(); VERBOSE = a.verbose
    if a.check: check_online(); sys.exit()
    if a.out: OUT = Path(a.out)
    for s in a.sets.split(","):
        for c in a.conds.split(","):
            for b in a.bases.split(","): [train(s, c, b, a.seeds, a.hidden, a.lr, a.wd, few=a.few, subset=j) for j in (range(5) if a.few else [0])]
