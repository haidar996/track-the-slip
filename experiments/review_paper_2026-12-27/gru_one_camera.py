"""The GRU of the paper is ONE network for all five cameras and learns the mean squared error of six horizons.  Every filter learns for one camera and for the error 0.5 s ahead.  Is the GRU behind only because of this?

RULES, written before the first run (2026-12-27); an analysis on development launches, the locked final test is not repeated:
  Network : the strongest GRU of the paper (1850 launches of B, three seeds, outputs/gru_mismatch_x1500_s?.pt) learns on, now only with the realistic camera and with the goal of the filters (eq. 12 of the paper: mean over the launches of the root mean squared error 0.5 s ahead).
  Learning: Adam, step size 3e-4, batches of 32 launches; mirrored launches and new camera noise in every epoch, as before; at most 40 epochs; stop after 8 epochs without a smaller error on the 75 validation launches of B; the best epoch is kept (epoch 0 = the GRU as it was).
            (Technical change before any epoch was finished, because the computer is slow on battery: the same camera noise is calculated for all pictures at once, pictures after the last scored one are cut off, and a batch holds launches of similar length.  "check" compares this with the old program number by number.)
  Test    : simulator C, realistic camera, development launches (validation and test part; no method learned on them), 0.5 s ahead, mean of the three seeds.  For information: test part of B.
  Decision: the sentence "Networks without the right law stay behind with this amount of data" stays if the rolling filter + mu is still better than the new GRU (one-sided Wilcoxon p < 0.05 and 95 % interval of the difference above zero); otherwise it is changed.  Reported whatever comes out.
Usage: python3 -W ignore -B gru_one_camera.py check      gru_one_camera.py learn SEED [EPOCHS]      gru_one_camera.py table"""
import os, sys, json, time; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[2]; A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = [str(R), str(R / "experiments")]; OUT = R / "outputs/review_paper/gru"
import numpy as np


def tools():
    """The GRU program for simulator B, and the two fast steps: cut a launch, camera noise for all pictures at once."""
    os.environ.update(GRU_BOX="xform", GRU_RESID="0", GRU_EXTRA="1500", PHYSICS="mismatch", ARM="retrain"); import step_8b_gru_forecaster as G; HZ, NH, cam, p = G.HZ, G.NH, G.S.cam, G.CONDITIONS["all_real"]
    def cut(r): v = np.flatnonzero(np.hypot(*r["true_v"].T) >= 0.05); n = min(len(r["uvz"]), max(60, v[-1] + 35 if len(v) else 35)); return {**r, **{k: r[k][:n] for k in ("frame_t", "uvz", "true_xy", "true_v")}}
    def noisy(r, seed):
        """sensing.sensor.Sensor.apply for the realistic camera, with the same random numbers in the same order."""
        q = r["uvz"]; pl = p.loss_rate / p.mean_gap / (1 - p.loss_rate); lost, L = False, np.zeros(len(q), bool)
        for k, u in enumerate(np.random.default_rng([seed, 0]).random(len(q)).tolist()): lost = (not u < 1 / p.mean_gap) if lost else u < pl; L[k] = lost
        ok = ~L & ~np.isnan(q[:, 0]); n = np.random.default_rng([seed, 1]).standard_normal((ok.sum(), 3)); u, v, z = q[ok].T; a, b = (u + p.jitter_px * n[:, 0] - cam.cx) / cam.f, (v + p.jitter_px * n[:, 1] - cam.cy) / cam.f; z = z + p.k_depth * z ** 2 * n[:, 2]; zc = z + cam.radius / np.sqrt(1 + a * a + b * b)
        xy = np.full((len(q), 2), np.nan); xy[ok] = np.c_[a * zc, -b * zc]; return xy, ok
    def seq(r, seed, rng=None):
        """Features, and the true place 0.54 s after each picture (0.5 s after it arrives, 40 ms late) relative to the last detection: between the pictures 32 and 33.  With rng: mirrored, and the first pictures left out."""
        xy, ok = noisy(r, seed); k = int(rng.integers(0, 19)) if rng is not None else 0; xy, ok, txy, tv, box = xy[k:], ok[k:], r["true_xy"][k:], r["true_v"][k:], G.BOX
        if rng is not None: xy, txy, box = G.transform(xy, txy, G.BOX, rng.choice([-1, 1]), rng.choice([-1, 1]), rng.random() < 0.5)
        G.HZ, G.NH = [32 / 60, 33 / 60], [32, 33]
        try: X, Y, M = G.build(xy, ok, txy, tv, box, r["frame_t"][k:])
        finally: G.HZ, G.NH = HZ, NH
        m = M[:, 1] * (np.arange(len(X)) >= np.argmax(X[:, 2] > 0) + 6); n = np.flatnonzero(m); n = n[-1] + 1 if len(n) else 1; return X[:n], (0.6 * Y[:, :2] + 0.4 * Y[:, 2:])[:n], m[:n]
    return G, cut, noisy, seq


def check():
    """The fast camera against dataset.apply_condition, and the features and targets against the old program, on 30 launches."""
    G, cut, noisy, seq = tools(); w = [0.0, 0.0, 0.0]
    for i in sorted(G.S.SPLIT["train"])[:15] + G.S.SPLIT["train"][::24]:          # the first launches are the slowest = shortest
        [seq(cut(G.load_raw([i])[0]), 5 + q, np.random.default_rng(q)) for q in range(3)]
        r = G.load_raw([i])[0]; a = G.apply_condition(G.S.cam, r, G.CONDITIONS["all_real"], 77 + i); c = cut(r); xy, ok = noisy(c, 77 + i); n = len(xy); assert (ok == a["valid"][:n]).all(); w[0] = max(w[0], np.nanmax(np.abs(xy - a["xy"][:n]), initial=0)); X, Y, m = seq(c, 77 + i)
        X0, Y0, M0 = G.build(a["xy"], a["valid"], a["true_xy"], a["true_v"], G.BOX, a["t_capture"]); k = len(X); w[1] = max(w[1], np.abs(X - X0[:k]).max()); s = m > 0; f = np.arange(len(a["valid"])); t = np.stack([np.interp(f + 32.4, f, a["true_xy"][:, j]) for j in (0, 1)], 1) - np.stack([np.interp(f + 30, f, a["true_xy"][:, j]) for j in (0, 1)], 1); w[2] = max(w[2], np.abs((Y - Y0[:k, 6:8] - t[:k])[s & (M0[:k, 3] > 0)]).max(initial=0)); assert s.sum() == ((M0[:, 3] > 0) & (f >= np.argmax(a["valid"]) + 6) & (f < len(f) - 33)).sum()
    print(f"30 launches: largest difference of a position {w[0]:.1e} m, of a feature {w[1]:.1e}, of a target {w[2]:.1e} m; the same pictures are seen and scored")


def learn(seed, epochs=40):
    G, cut, noisy, seq = tools(); import torch
    seed = int(seed); torch.manual_seed(900 + seed); rng = np.random.default_rng(900 + seed); c = torch.load(R / "outputs" / f"gru_mismatch_x1500_s{seed}.pt", weights_only=False); mu, sd = c["mu"], c["sd"]
    raw = [cut(r) for r in G.load_raw(G.S.SPLIT["train"])]
    for i in range(1500): z = np.load(R / "outputs/extra_train_mismatch" / f"launch_{i:04d}.npz"); raw.append(cut({k: z[k] for k in ("frame_t", "uvz", "true_xy", "true_v")}))
    val = [cut(r) for r in G.load_raw(G.S.SPLIT["val"])]; size = np.array([len(r["uvz"]) for r in raw]); assert len(raw) == 1850 and len(val) == 75
    def pack(S):
        T = max(len(x[0]) for x in S); X, Y, M = np.zeros((len(S), T, 9), np.float32), np.zeros((len(S), T, 2), np.float32), np.zeros((len(S), T), np.float32)
        for b, (x, y, m) in enumerate(S): X[b, :len(x)], Y[b, :len(x)], M[b, :len(x)] = (x - mu) / sd, y, m
        return map(torch.from_numpy, (X, Y, M))
    def loss(net, X, Y, M): o = net(X)[0]; e = ((0.84 * o[..., 6:8] + 0.16 * o[..., 8:10] - Y) ** 2).sum(-1); n = M.sum(1); g = n > 0; return torch.sqrt((e * M).sum(1)[g] / n[g] + 1e-10).mean()          # the outputs 0.5 and 0.75 s ahead, straight line between them as in the evaluation
    net = G.Net(); net.load_state_dict(c["state"]); opt = torch.optim.Adam(net.parameters(), lr=3e-4); V = tuple(pack([seq(r, 5000 + j) for j, r in enumerate(val)])); OUT.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(): v = float(loss(net, *V))
    best, bad, log = (v, 0, {k: x.clone() for k, x in net.state_dict().items()}), 0, [1000 * v]; print(f"seed {seed}: validation error before {1000 * v:.1f} mm", flush=True)
    for ep in range(1, int(epochs) + 1):
        t = time.time(); p = rng.permutation(len(raw)); p = np.concatenate([q[np.argsort(size[q])] for q in (p[i:i + 256] for i in range(0, len(p), 256))]); B = [p[i:i + 32] for i in range(0, len(p), 32)]; rng.shuffle(B); tl = []
        for b in B: l = loss(net, *pack([seq(raw[j], int(rng.integers(1, 2 ** 31)), rng) for j in b])); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tl.append(float(l))
        with torch.no_grad(): v = float(loss(net, *V))
        log.append(1000 * v); better = v < best[0]; bad = 0 if better else bad + 1; best = (v, ep, {k: x.clone() for k, x in net.state_dict().items()}) if better else best; print(f"  epoch {ep:2d}: learning {1000 * np.mean(tl):.1f}, validation {1000 * v:.1f} mm ({time.time() - t:.0f} s){' *' if better else ''}", flush=True)
        q = OUT / f"s{seed}.part"; torch.save(dict(state=best[2], mu=mu, sd=sd, epoch=best[1], val_mm=1000 * best[0], log=log), q); q.replace(OUT / f"gru_all_real_s{seed}.pt")
        if bad >= 8: break
    print(f"seed {seed}: best epoch {best[1]}, validation error {1000 * best[0]:.1f} mm", flush=True)


def table():
    import torch, step_11e_evaluate_all as E; from scipy.stats import wilcoxon; L, K = E.L, E.K
    def line(text, a, b): o = np.isfinite(a) & np.isfinite(b); d = (a - b)[o]; r = np.random.default_rng(20270110); m = d[r.integers(0, len(d), (10000, len(d)))].mean(1); lo, hi = np.percentile(m, (2.5, 97.5)); p = wilcoxon(d, alternative="greater").pvalue; print(f"   {text}: {d.mean():+.1f} mm [{lo:+.1f}, {hi:+.1f}], one-sided p = {p:.1e}, {(d > 0).sum()} of {len(d)} launches"); return lo > 0 and p < .05
    for s, ids in (("C", L.SPLIT["val"] + L.SPLIT["test"]), ("B", L.SPLIT["test"])):
        rec = E.R.records(s, "all_real", ids); D = K.make_data(rec, L.HS3, L.prepare); f = {n: 1000 * K.launch_rms(E.learned_filter("B", "all_real", n), D, L.GEO, n.startswith("slip"))[:, 1] for n in ("roll+mu", "slip+mu")}
        old, new = (np.stack([E.launch_error(E.gru(p, rec, D), D)[:, 1] for p in P]) for P in ([R / "outputs" / f"gru_mismatch_x1500_s{k}.pt" for k in range(3)], [OUT / f"gru_all_real_s{k}.pt" for k in range(3)]))
        print(f"{s}, realistic camera, {np.isfinite(f['slip+mu']).sum()} development launches, 0.5 s ahead: GRU of the paper {np.nanmean(old):.1f} (seeds {np.round(np.nanmean(old, 1), 1)}), GRU for this camera {np.nanmean(new):.1f} (seeds {np.round(np.nanmean(new, 1), 1)}), rolling + mu {np.nanmean(f['roll+mu']):.1f}, slip + mu {np.nanmean(f['slip+mu']):.1f} mm")
        ok = line("GRU for this camera - rolling + mu", new.mean(0), f["roll+mu"]); line("GRU for this camera - slip + mu", new.mean(0), f["slip+mu"]); line("GRU of the paper - GRU for this camera", old.mean(0), new.mean(0))
        if s == "C": print("   -> DECISION:", "the sentence stays: the network is still behind the rolling filter" if ok else "the sentence must be changed")


if __name__ == "__main__": learn(*A[1:]) if A[0] == "learn" else check() if A[0] == "check" else table()
