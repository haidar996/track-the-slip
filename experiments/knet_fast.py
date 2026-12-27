"""Faster version of estimators.knet.run_batch with the same result (KalmanNet training, plan step 4).  The frozen file is not changed.
Two changes, both without effect on loss and gradient:
  1. the forecasts of all scored frames are computed together at the end, not one frame after the other (they do not influence the filter);
  2. the loop stops at the last frame that any launch of the batch is scored on.
Check: python3 experiments/knet_fast.py   (loss, gradient and error of every launch against the original, all five camera conditions)"""
import math, sys, time
from pathlib import Path
import torch
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
from estimators.knet import propagate_t, features


def run_batch(net, data, c, E, L, obs, horizon=0.5, every=6, warmup=0.1, max_h=0.005, w_now=0.1):
    """Same arguments and results as estimators.knet.run_batch."""
    t, ta, Z, V, ok = data["t"], data["ta"], data["Z"], data["V"], data["ok"]; B, T = V.shape; tl = t.tolist()
    first = torch.where(V.any(1), V.int().argmax(1), torch.full((B,), T)); K6 = torch.arange(0, T, every)                     # frame of the first detection
    EV = ok[:, K6] & (K6[None] >= first[:, None]) & (t[K6][None] - t[first.clamp(max=T - 1)][:, None] >= warmup); some = EV.any(0); stop = int(K6[some][-1]) + 1; keep = {}
    S = torch.zeros(B, 4); hdn = torch.zeros(B, net.gru.hidden_size); ready = torch.zeros(B, dtype=torch.bool); last = torch.full((B, 2), float("nan"))
    S_prev_upd = torch.zeros(B, 4); ds_upd = torch.zeros(B, 4); y_prev = torch.zeros(B, 2); t_valid = torch.zeros(B)
    for k in range(stop):                                 # the filter: as in the original
        z, val = Z[:, k], V[:, k]; same = val & torch.all(z == last, dim=1); last = torch.where(val[:, None], z, last); val = val & ~same; bounce = torch.zeros(B, dtype=torch.bool)
        if k > 0:
            dt = tl[k] - tl[k - 1]; n = max(1, math.ceil(dt / max_h - 1e-9)); h = dt / n; Sn = S
            for _ in range(n): Sn, bf = propagate_t(Sn, h, c, E, L, obs); bounce = bounce | bf
            S = torch.where(ready[:, None], Sn, S)
        upd, init = val & ready, val & ~ready
        if bool(upd.any()):
            y = z - S[:, :2]; feat = features(y, S - S_prev_upd, ds_upd, y_prev, tl[k] - t_valid, bounce); K, hn = net(feat, hdn); Sn = S + torch.einsum("bij,bj->bi", K, y); u = upd[:, None]
            ds_upd = torch.where(u, Sn - S, ds_upd); S = torch.where(u, Sn, S); hdn = torch.where(u, hn, hdn); y_prev = torch.where(u, y, y_prev); S_prev_upd = torch.where(u, S, S_prev_upd)
            t_valid = torch.where(upd, torch.full_like(t_valid, tl[k]), t_valid)
        if bool(init.any()):
            S = torch.where(init[:, None], torch.cat([z, torch.zeros(B, 2)], 1), S); S_prev_upd = torch.where(init[:, None], S, S_prev_upd); ready = ready | init; t_valid = torch.where(init, torch.full_like(t_valid, tl[k]), t_valid)
        if k % every == 0 and bool(some[k // every]): keep[k] = S
    ks = sorted(keep); X = torch.stack([keep[k] for k in ks]); j, b = torch.nonzero(EV[:, torch.tensor(ks) // every].T, as_tuple=True); s = X[j, b]; f = torch.tensor(ks)[j]              # all scored states in one table
    d0 = ta[f] - t[f]; m = torch.where(d0 > 0, torch.ceil(d0 / 0.01).clamp(min=1), torch.zeros_like(d0)); parts, order = [], []
    for q in m.unique().tolist():                         # up to the arrival time (number of steps as in the original)
        i = torch.nonzero(m == q)[:, 0]; x = s[i]
        for _ in range(int(q)): x, _bf = propagate_t(x, d0[i] / q, c, E, L, obs)
        parts.append(x); order.append(i)
    now = torch.cat(parts)[torch.argsort(torch.cat(order))]; x = now; n = max(1, math.ceil(horizon / 0.01))
    for _ in range(n): x, _bf = propagate_t(x, horizon / n, c, E, L, obs)
    tn, th = data["target_now"][b, f], data["target"][b, f]; en2 = torch.hypot(now[:, 0] - tn[:, 0], now[:, 1] - tn[:, 1]) ** 2; eh2 = torch.hypot(x[:, 0] - th[:, 0], x[:, 1] - th[:, 1]) ** 2
    cnt = torch.zeros(B).index_add(0, b, torch.ones_like(eh2)); has = cnt > 0
    rms_h = torch.sqrt(torch.zeros(B).index_add(0, b, eh2)[has] / cnt[has]); rms_n = torch.sqrt(torch.zeros(B).index_add(0, b, en2)[has] / cnt[has])
    return rms_h.mean() + w_now * rms_n.mean(), rms_h.detach(), rms_n.detach()


if __name__ == "__main__":
    import os; os.environ.setdefault("PHYSICS", "sim_c"); conds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["ideal", "noise", "all_real", "all_plane", "dropout_silent_noisy"]; sys.argv = ["x", "ideal"]
    import step_2a_train_knet as T
    from estimators import knet
    torch.set_num_threads(1); torch.manual_seed(1)
    for cond in conds:
        d = T.load(cond, T.SPLIT["train"][100:112]); net = knet.GainNet()
        with torch.no_grad(): [p.add_(0.02 * torch.randn_like(p)) for p in net.parameters()]         # a net that changes the gain
        out = []
        for f in (knet.run_batch, run_batch): net.zero_grad(); t0 = time.time(); l, rh, rn = f(net, d, .6, .6, T.GEO["L"], T.GEO["obs"]); l.backward(); out.append((float(l), rh, rn, torch.cat([p.grad.flatten() for p in net.parameters()]), time.time() - t0))
        a, b = out; print(f"{cond:21s} loss {1000 * a[0]:.4f} mm, difference {1000 * abs(a[0] - b[0]):.1e} mm; launches {1000 * float((a[1] - b[1]).abs().max()):.1e} mm; gradient {float(a[3].abs().max()):.3f}, difference {float((a[3] - b[3]).abs().max()):.1e}; time {a[4]:.1f} -> {b[4]:.1f} s", flush=True)
