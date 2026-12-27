"""AFTER the evaluations, an analysis and no test: the strongest opponent of the simulation, a small network on top of the rolling filter, on real balls (network, inputs, loss, step size and number of steps of experiments/step_11f_residual.py, unchanged).
  net25.py small    2026: learns on the 90 old hits -> 242 test hits;   2025: learns on the 40 hits -> 281 test hits
  net25.py large    2025: learns on 372 hits (90 + 242 of 2026, 40 of 2025), about as many as the launches in simulation -> 281 test hits
In the network's favour: mirrored hits, and the best epoch is chosen on a quarter of the learning matches (large: on the 40 hits of 2025, the event of the test).  The filter below it is the tested rolling filter of the event."""
import sys, json, math, time; sys.dont_write_bytecode = True; A = sys.argv[1:]; sys.argv = sys.argv[:1]
from pathlib import Path
R0 = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R0 / "experiments/real_ball"), str(R0 / "experiments"), str(R0)]
import numpy as np, torch, step_11f_residual as S, real_data as RD, real_test as T, slipkf as K
from functools import partial
NEW = R0 / "outputs/real_ball_2025"; OUT = NEW / "net"; OUT.mkdir(exist_ok=True); J = json.loads((NEW / "result.json").read_text()); KF = K.SlipKF; GLOB = RD.glob
class names:
    def __init__(s, keep): s.keep = keep
    def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(s.keep) if (Path(p).parent / f"{k}.npz").exists()]
def load(folder, keep, off): RD.OFFSET, RD.glob = off, names(keep) if keep else GLOB; return RD.load_hits(folder)
def data(H, num, slip):
    """Readings, residuals, scored times; check: the traced filter has the errors of the batch filter."""
    class F(KF):
        def __init__(s, n, sl, obs=None): KF.__init__(s, n, sl, L=RD.L, obs=None)
    S.K.SlipKF = F; D = RD.build(H, T.HS)[0]; X, f = S.trace(num, slip, [dict(t_capture=h["t"], xy=h["Z"], valid=h["use"]) for h in H], D, box=(0, 0, 0, 0)); S.K.SlipKF = KF
    n = np.concatenate([np.arange(int(b)) + o // 6 for o, b in zip(D["off"], D["nb"])]); ok, tg = D["ok"].reshape(-1, 3), D["tg"].reshape(-1, 3, 2); e2 = ((f - tg) ** 2).sum(-1) * ok; e = np.array([np.sqrt(e2[o // 6:o // 6 + b].sum(0) / np.maximum(c, 1)) for o, b, c in zip(D["off"], D["nb"], D["count"])]); q = np.where(D["count"] > 0, e, np.nan) - K.launch_rms(num, D, RD.GEO, slip); w = np.nanmax(np.abs(q)); assert w < 1e-3 and np.nanmax(np.abs(np.nanmean(q, 0))) < 1e-5, w          # not exactly 0: with an irregular clock the online filter crosses a gap of more than 20 ms in two steps, the batch filter in one
    return D, X, f
def train(H, val, num, slip, seed, tag):
    """step_11f.train for one learning set.  Mirrored: only at the line towards the wall, the one symmetry of the real hits."""
    p = OUT / f"{tag}_s{seed}.pt"; 
    if p.exists(): return torch.load(p, weights_only=False)
    a, b = ([h for h, v in zip(H, val) if v == w] for w in (False, True)); (D, X, F), (Dv, Xv, Fv) = data(a, num, slip), data(b, num, slip); m, sd = S.normal(X); sd = np.where(sd < 1e-9, 1.0, sd); t = lambda D, X, F: (S.pad((X - m) / sd, D), S.pad(D["tg"].reshape(-1, 3, 2) - F, D), S.pad(D["ok"].reshape(-1, 3).astype(np.float32), D)); XT, RT, OT = t(D, X, F); Xq, Rq, Oq = t(Dv, Xv, Fv)
    e0, has = S.rms((RT ** 2).sum(-1), OT); scale = np.array([float(e0[:, j][has[:, j]].mean()) for j in range(3)]); sc = torch.tensor(scale, dtype=torch.float32); ev, hv = S.rms((Rq ** 2).sum(-1), Oq); start = 1000 * float(ev[:, 1][hv[:, 1]].mean())
    torch.manual_seed(seed); g = np.random.default_rng([seed, 11]); net = S.Net(scale); opt = torch.optim.Adam(net.parameters(), lr=6e-3, weight_decay=1e-4); n = len(a); parts = math.ceil(n / 32); epochs = math.ceil(880 / parts); best = (start, 0, {k: v.clone() for k, v in net.state_dict().items()}); mean, s0 = torch.tensor(m / sd, dtype=torch.float32), torch.zeros(1)
    for ep in range(1, epochs + 1):
        for z in opt.param_groups: z["lr"] = 6e-3 * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (ep - 1) / epochs)))
        for i in np.array_split(g.permutation(n), parts):
            i = torch.from_numpy(i); one = torch.ones(len(i), 1, 1); sy = torch.from_numpy(g.choice([-1.0, 1.0], (len(i), 1, 1)).astype(np.float32)); X1, R1 = S.turn(XT[i] + mean, RT[i], one, sy, 0 * one); X1 = X1 - mean
            e, h = S.rms(((net(X1) - R1) ** 2).sum(-1), OT[i]); loss = sum(e[:, j][h[:, j]].mean() / sc[j] for j in range(3)) / 3; opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        with torch.no_grad(): e, h = S.rms(((net(Xq) - Rq) ** 2).sum(-1), Oq); v = 1000 * float(e[:, 1][h[:, 1]].mean())
        if v < best[0] - 1e-3: best = (v, ep, {k: x.clone() for k, x in net.state_dict().items()})
    r = dict(net=best[2], mean=m, sd=sd, scale=scale, numbers=num, slip=slip); torch.save(r, p); print(f"   {tag} seed {seed}: {n} hits, {int(val.sum())} for the epoch; validation {start:.1f} -> {best[0]:.1f} mm, epoch {best[1]} of {epochs}", flush=True); return r
def test(H, c):
    D, X, F = data(H, c["numbers"], c["slip"]); net = S.Net(c["scale"]); net.load_state_dict(c["net"])
    with torch.no_grad(): Y = net(S.pad((X - c["mean"]) / c["sd"], D)); e, h = S.rms(((Y - S.pad(D["tg"].reshape(-1, 3, 2) - F, D)) ** 2).sum(-1), S.pad(D["ok"].reshape(-1, 3).astype(np.float32), D))
    return np.where(h.numpy(), 1000 * e.numpy(), np.nan)
def quarter(H, seed):
    """Whole matches with together about a quarter of the hits: of 300 random draws the one nearest to a quarter."""
    m = np.array([h["match"] for h in H]); u, g = np.array(sorted(set(m))), np.random.default_rng([seed, 5]); W = [np.isin(m, g.permutation(u)[:g.integers(1, len(u))]) for _ in range(300)] if len(u) > 3 else [m == g.permutation(u)[0]]; near = sorted(W, key=lambda w: abs(w.sum() - len(H) / 4)); return near[0]
def report(H, E, ours, roll, name):
    m = np.array([h["match"] for h in H]); e = np.mean(E, 0); print(f"{name}: network on the rolling filter {np.nanmean(e, 0).round(1)}, seeds at 0.5 s {[round(float(np.nanmean(x[:, 1])), 1) for x in E]}; rolling {np.nanmean(roll, 0).round(1)}; ours {np.nanmean(ours, 0).round(1)} mm")
    for a, b, t in ((ours, e, "ours against the network"), (e, roll, "network against rolling")): r = T.compare(a[:, 1], b[:, 1], m); print(f"   {t}, 0.5 s: {r['difference']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}], {r['matches_better']} of {r['matches']} matches", flush=True)
    np.save(OUT / f"{name.split()[0]}.npy", e)
best = lambda d, v: min((json.loads((NEW / d / f"{v}_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_mm"])["numbers"]; Q = json.loads(T.LOCKED.read_text()); z5 = np.load(NEW / "result.npz", allow_pickle=True); u = z5["kind"] == 0; z6 = np.load(T.NEW / "result.npz")
fit = lambda q: {k: v for k, v in q.items() if k in K.SPEC}; r5, r6 = fit(best("learned", "roll")), Q["roll+mu"]["numbers"]; O, N = load(T.OLD, None, 12.0), load(T.NEW, None, 12.0); H5, L5 = load(NEW, J["test_matches"], J["offset_mm"]), load(NEW, J["learning_matches"], J["offset_mm"])
if A[0] == "small":
    report(N, [test(N, train(O, quarter(O, s), r6, False, s, "2026_90")) for s in range(3)], z6["E|slip+mu"], z6["E|roll+mu"], "2026_90 hits"); report(H5, [test(H5, train(L5, quarter(L5, s), r5, False, s, "2025_40")) for s in range(3)], z5["E|ours"][u], z5["E|rolling"][u], "2025_40 hits")
else:
    B = O + N + L5; v = np.r_[np.zeros(len(O) + len(N), bool), np.ones(len(L5), bool)]; report(H5, [test(H5, train(B, v, r5, False, s, "2025_372")) for s in range(3)], z5["E|ours"][u], z5["E|rolling"][u], "2025_372 hits")
