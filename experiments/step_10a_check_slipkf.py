#!/usr/bin/env python3
"""Step 3, code checks of slipkf.py (docs/step3_design.md, section 4).  Nothing is learned; only training and validation launches of physics B.
  law      the filter's motion law with the TRUE parameters of a launch, started from its true state, against the stored recordings.  The filter has no
           floor tilt; the check adds the tilt from outside to show that nothing else is missing.
  grad     exact gradient against central differences, launch by launch, both laws.
  jax      C++ core against the independent JAX implementation: error of every launch and gradient (JAX needs minutes to compile).
  pilot    the filter with the PILOT's constants must give about the pilot's validation errors.
  online   the online class against the batch code on camera data with dropouts and noise, and its time per camera frame.
Usage: python3 experiments/step_10a_check_slipkf.py law|grad|jax|pilot|online"""
import ctypes, json, math, os, sys, time
os.environ["PHYSICS"] = "mismatch"
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root))
import slipkf as K
from dataset import CONDITIONS, apply_condition
from estimators.ekf_mu_batch import prepare
from sensing.camera import Pinhole
RAW = root / "outputs" / "raw_60hz_h3_f49_sq480_with_arm_mismatch"; SPLIT = json.loads((root / "split_500.json").read_text()); cam = Pinhole(3.0, 49.0, 480, 480); geo = K.geometry(1.22, (-0.041, 0.0, 0.143, 0.125))
recs = lambda ids, cond: [apply_condition(cam, np.load(RAW / f"launch_{i:04d}.npz"), CONDITIONS[cond], 1000 + i) for i in ids]


def law(n=60):
    move, p = K._core.slipkf_move, K._p
    for dt in (0.002, 0.010, 1 / 60, 0.020):
        out = []
        for i in SPLIT["train"][:n]:
            z = np.load(RAW / f"launch_{i:04d}.npz"); th = K._th({**K.default(True, 0, 0), **{k: float(z["phys_" + k]) for k in ("mu_s", "a0", "k", "e_wall", "e_arm", "beta", "mu_w")}}); v = z["v0"]; w = (1 - float(z["phys_slip0"])) * np.array([-v[1], v[0]])
            for T in (np.zeros(2), z["phys_tilt"].astype(float)):
                s = np.array([*z["p0"], *v, *w, 0.0, math.log(float(z["phys_a0"])), 0.0]); e = []
                for k in range(1, int(round(0.5 / dt)) + 1):
                    move(p(s), ctypes.c_double(dt), 1, p(th), p(geo), 1); roll = math.hypot(s[2] - s[5], s[3] + s[4]) < 1e-9
                    if math.hypot(s[2], s[3]) > 1e-6: a = T * (5 / 7 if roll else 1.0); s[:2] += 0.5 * a * dt * dt; s[2:4] += a * dt; s[4:6] = (-s[3], s[2]) if roll else s[4:6]
                    e.append(s[:2].copy())
                e = np.array(e); t = dt * np.arange(1, len(e) + 1); out.append(1000 * np.hypot(*(e[:, j] - np.interp(t, z["t_phys"][:300], z["pos"][:300, j]) for j in (0, 1))).max())
        o = np.array(out).reshape(-1, 2); print(f"  step {1000 * dt:4.1f} ms, 0.5 s, {n} launches: largest difference, median / max: {np.median(o[:, 0]):.2f} / {o[:, 0].max():.2f} mm; with the floor tilt added {np.median(o[:, 1]):.2f} / {o[:, 1].max():.2f} mm")


def grad(n=40):
    for cond in ("ideal", "dropout_silent_noisy"):
        D = K.make_data(recs(SPLIT["train"][100:100 + n], cond), (0.5,), prepare)
        for slip in (True, False):
            on = np.isin(K.NAMES, K.active(slip, True, True)); v = K.to_vec(K.default(slip, True, True)); g = np.array([K.loss_grad(v, on, D, geo, slip, ids=[i])[1] for i in range(n) if D["count"][i, 0]]); num = []
            for j in np.flatnonzero(on):
                d = np.zeros(len(v)); d[j] = 1e-6; a, b = (K.launch_rms(K.to_params(v + s * d, on), D, geo, slip)[D["count"][:, 0] > 0, 0] for s in (1, -1)); num.append((a - b) / 2e-6)
            e = np.abs(np.array(num).T - g[:, on]).max(1); size = np.abs(g).max(); print(f"  {cond:21s} {'slip' if slip else 'rolling':8s}: {len(e)} launches x {on.sum()} numbers, largest derivative {size:.3f}; difference per launch 50 / 90 / 100 %: {np.median(e):.1e} / {np.percentile(e, 90):.1e} / {e.max():.1e}")


def jax(n=16):
    import slipkf_jax as J, jax.numpy as jnp
    R = recs(SPLIT["train"][100:100 + n], "dropout_silent_noisy"); D = K.make_data(R, (0.5,), prepare); P, _ = J.make_data(R, (0.5,), prepare, tracks=4); hs = J.horizons((0.5,)); jg = J.geometry(1.22, (-0.041, 0.0, 0.143, 0.125)); ok = D["count"][:, 0] > 0
    for slip in (True, False):
        t = time.time(); on = np.isin(K.NAMES, K.active(slip, True, True)); v = K.to_vec(K.default(slip, True, True)); a = 1000 * K.launch_rms(K.to_params(v, on), D, geo, slip)[ok, 0]; b = 1000 * np.asarray(J.rms_many(v[None], on[None], P, jg, slip, 1, hs))[0, ok, 0]
        print(f"  {'slip' if slip else 'rolling'} law, {ok.sum()} launches: largest difference of the error of a launch {np.abs(a - b).max():.1e} mm ({time.time() - t:.0f} s)", flush=True)
        l, g = K.loss_grad(v, on, D, geo, slip); m, h = (np.asarray(x)[0] for x in J.loss_grad(jnp.asarray(v[None]), on[None], P, jg, slip, 1, hs)); print(f"      gradient: largest entry {np.abs(g).max():.4f}, largest difference {np.abs(g - h).max():.1e} ({time.time() - t:.0f} s)", flush=True)


def pilot():
    old = {("ideal", 0): 38.0, ("ideal", 1): 36.3, ("all_real", 0): 59.9, ("all_real", 1): 55.3}
    for (cond, mu), o in old.items():
        i = cond == "ideal"; q = 0.1 if mu or not i else 0.5; th = K.default(True, mu, False); th.update(mu_s=.275, a0=.45, k=.05, e_wall=.75, e_arm=.65, beta=.02, mu_w=.2, sigma=.005 if i else .015, q=q, q_w=q, sig_b=.13 if i else .05, sig_w=.15, s0=.4, s_m=0.)
        if mu: th.update(s_l=.6, q_mu=1e-3)
        D = K.make_data(recs(SPLIT["val"], cond), (0.2, 0.5, 1.0), prepare); m = [1000 * np.nanmean(K.launch_rms(th, D, geo, True, nsub=k), 0) for k in (1, 3)]
        print(f"  {cond:8s} slip{'+mu' if mu else '   '}: h0.5 {m[0][1]:.1f} mm (pilot {o}); with 3 steps per frame {m[1][1]:.1f}; h0.2 {m[0][0]:.1f}, h1.0 {m[0][2]:.1f}")


def online():
    R = recs(SPLIT["train"][100:130], "dropout_silent_noisy"); A = prepare(R, horizon=0.5); D = K.make_data(R, (0.5,), prepare)
    for slip in (True, False):
        num = K.default(slip, True, True); a = 1000 * K.launch_rms(num, D, geo, slip)[:, 0]; b, tu, tf = [], [], []; kf = K.SlipKF(num, slip)
        for j, r in enumerate(R):
            kf.reset(); e = []
            for k, t in enumerate(r["t_capture"]):
                xy, val = r["xy"][k], bool(r["valid"][k]); t0 = time.perf_counter(); kf.update(float(t), xy, val); t1 = time.perf_counter(); tu.append(t1 - t0)
                if k % K.EVERY == 0 and kf.ready and A["ok"][j, k]: t1 = time.perf_counter(); f = kf.forecast(float(r["t_arrival"][k] - t) + 0.5); tf.append(time.perf_counter() - t1); e.append((f[0] - A["target"][j, k, 0]) ** 2 + (f[1] - A["target"][j, k, 1]) ** 2)
            b.append(1000 * math.sqrt(np.mean(e)) if e else np.nan)
        print(f"  {'slip' if slip else 'rolling'} law, {len(R)} launches: online against batch, largest difference {np.nanmax(np.abs(a - np.array(b))):.1e} mm; time per camera frame median {1e3 * np.median(tu):.3f} ms (99 %: {1e3 * np.percentile(tu, 99):.3f}), 0.5 s forecast {1e3 * np.median(tf):.3f} ms")


if __name__ == "__main__": print(sys.argv[1]); dict(law=law, grad=grad, jax=jax, pilot=pilot, online=online)[sys.argv[1]]()
