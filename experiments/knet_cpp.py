"""KalmanNet training in C++ (knet_core.cpp): the same loss and gradient as estimators.knet.run_batch (frozen file, not changed), about 50 times faster.
Checks:  python3 experiments/knet_cpp.py [conditions]            loss, error of every launch and gradient against the original torch code, all five camera conditions
         PHYSICS=mismatch python3 experiments/knet_cpp.py repeat ideal 1       trains a run of December again and compares it with the stored history
         python3 experiments/knet_cpp.py forecast                       the fast forecast against estimators.model.forecast"""
import ctypes, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, torch
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
_P = ctypes.POINTER(ctypes.c_double)


def _build():
    src, so = Path(__file__).with_name("knet_core.cpp"), root / "outputs" / "build" / "knet_core.so"; so.parent.mkdir(exist_ok=True)
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime: tmp = so.with_suffix(f".{os.getpid()}.tmp"); subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-fopenmp-simd", "-fno-math-errno", "-shared", "-fPIC", str(src), "-o", str(tmp)], check=True); os.replace(tmp, so)
    lib = ctypes.CDLL(str(so)); lib.knet_batch.restype = ctypes.c_double; return lib.knet_batch, lib.knet_forecast


_f, _forecast = _build(); _a = lambda x: x.ctypes.data_as(ctypes.c_void_p)


def _call(par, data, c, E, L, obs, horizon, every, warmup, max_h, w_now, want):
    n = lambda k, ty: np.ascontiguousarray(data[k].numpy(), ty); t, ta, Z, V, ok, tg, tn = n("t", float), n("ta", float), n("Z", float), n("V", np.uint8), n("ok", np.uint8), n("target", float), n("target_now", float); B, T = V.shape
    P = [np.ascontiguousarray(p.detach().numpy(), float) for p in par]; G = [np.zeros_like(p) for p in P]; ptr = lambda A: (ctypes.c_void_p * len(A))(*[x.ctypes.data for x in A]); rh, rn = np.empty(B), np.empty(B); geo = np.array([L, *obs], float); d = ctypes.c_double
    loss = _f(B, T, _a(t), _a(ta), _a(Z), _a(V), _a(ok), _a(tg), _a(tn), ptr(P), d(c), d(E), _a(geo), d(horizon), every, d(warmup), d(max_h), d(w_now), _a(rh), _a(rn), ptr(G) if want else None); k = np.isfinite(rh)
    return loss, torch.from_numpy(rh[k]), torch.from_numpy(rn[k]), [torch.from_numpy(g) for g in G]


def forecast(s, dt, c, E, L, obs, max_h=0.01):
    """Same arguments and results as estimators.model.forecast (check: python3 experiments/knet_cpp.py forecast)."""
    out = np.empty(4); d = ctypes.c_double; _forecast(_a(np.array(s, float)), d(dt), d(c), d(E), _a(np.array([L, *obs])), d(max_h), _a(out)); return tuple(out.tolist())


class _Loss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, box, args, *par): loss, box["h"], box["n"], ctx.g = _call(par, *args, True); return torch.tensor(loss, dtype=torch.float64)
    @staticmethod
    def backward(ctx, g): return (None, None, *[g * x for x in ctx.g])


def run_batch(net, data, c, E, L, obs, horizon=0.5, every=6, warmup=0.1, max_h=0.005, w_now=0.1):
    """Same arguments and results as estimators.knet.run_batch."""
    par, args = list(net.parameters()), (data, c, E, L, obs, horizon, every, warmup, max_h, w_now)
    if not torch.is_grad_enabled(): loss, rh, rn, _ = _call(par, *args, False); return torch.tensor(loss, dtype=torch.float64), rh, rn
    box = {}; return _Loss.apply(box, args, *par), box["h"], box["n"]


def check(T, knet, conds="ideal,noise,all_real,all_plane,dropout_silent_noisy"):
    for cond in conds.split(","):
        torch.manual_seed(1)
        d = T.load(cond, T.SPLIT["train"][100:112]); net = knet.GainNet(); out = []
        with torch.no_grad(): [p.add_(0.02 * torch.randn_like(p)) for p in net.parameters()]         # a net that changes the gain
        for f in (knet.run_batch, run_batch): net.zero_grad(); t0 = time.time(); l, rh, rn = f(net, d, .6, .6, T.GEO["L"], T.GEO["obs"]); l.backward(); out.append((float(l.detach()), rh, rn, torch.cat([p.grad.flatten() for p in net.parameters()]), time.time() - t0))
        a, b = out; print(f"{cond:21s} loss {1000 * a[0]:.4f} mm, difference {1000 * abs(a[0] - b[0]):.1e} mm; launches {1000 * max(float((a[1] - b[1]).abs().max()), float((a[2] - b[2]).abs().max())):.1e} mm; largest gradient {float(a[3].abs().max()):.3f}, difference {float((a[3] - b[3]).abs().max()):.1e}; time {a[4]:.2f} -> {b[4]:.3f} s", flush=True)


def repeat(T, knet, cond, seed):
    """A stored training run again, without writing any file of the original."""
    old = json.loads(T.phys.out_path("knet_train.json").read_text())[cond + (f"_s{seed}" if seed else "")]; knet.run_batch = run_batch; out = root / "outputs" / "build" / "knet_repeat"; (out / "outputs").mkdir(parents=True, exist_ok=True); T.root = out
    r = T.train(cond, seed, False); a, b = np.array(old["history_val_h05_mm"]), np.array(r["history_val_h05_mm"]); n = min(len(a), len(b)); d = np.abs(a[:n] - b[:n])
    print(f"stored run: best {old['val_h05_mm']:.6f} mm at epoch {old['best_epoch']} of {old['epochs_run']}, {old['minutes']:.0f} min; repeated: {r['val_h05_mm']:.6f} mm at epoch {r['best_epoch']} of {r['epochs_run']}, {r['minutes']:.1f} min\n  difference of the validation error after epoch 0, 1, 2, 5, 10, last common: " + ", ".join(f"{d[min(k, n - 1)]:.1e}" for k in (0, 1, 2, 5, 10, n - 1)) + " mm")


if __name__ == "__main__":
    if sys.argv[1:] == ["forecast"]:                                               # fast forecast against the original, 20 000 random states and times
        from estimators import model
        g = np.random.default_rng(0); m, box, ta, tb = 0.0, (-0.041, 0.0, 0.143, 0.125), 0.0, 0.0
        for _ in range(20000):
            x = (*g.uniform(-1.22, 1.22, 2), *g.normal(size=2) * g.uniform(0, 4)); A = (x, g.uniform(0, 4), g.uniform(0.2, 1.5), g.uniform(0.3, 0.95), 1.22, box); t = time.perf_counter(); a = forecast(*A); ta += time.perf_counter() - t; t = time.perf_counter(); b = model.forecast(*A); tb += time.perf_counter() - t; m = max(m, np.abs(np.subtract(a, b)).max())
        print(f"forecast: largest difference {m:.1e} (m, m/s); {1e6 * ta / 20000:.0f} instead of {1e6 * tb / 20000:.0f} microseconds"); sys.exit()
    A, sys.argv = sys.argv[1:], ["x", "ideal"]; os.environ.setdefault("PHYSICS", "sim_c")
    import step_2a_train_knet as T
    from estimators import knet
    torch.set_num_threads(1); repeat(T, knet, A[1], int(A[2])) if A[:1] == ["repeat"] else check(T, knet, *A)
