#!/usr/bin/env python3
"""Step 3 (docs/step3_design.md): learn the constants of the 8 filters {rolling law, slip law} x {friction fixed / adaptive} x {restitution
fixed / adaptive} of slipkf.py from the 350 training launches.

Goal      mean over launches of the RMS forecast error at 0.5 s (the number the paper reports); exact gradients.
Method    Adam on batches of 70 launches; same batches, number of steps and step sizes for all 8 filters.  Start 0 is the generic start of
          slipkf.SPEC, starts 1, 2, ... are random changes of it (the same change for the same number in every filter).
Selection none during learning: the numbers after the last step are kept.  (One slow validation launch that grazes the arm base flips the
          validation mean by 3 mm, so 'the best validation step' would pick luck; decided on 2026-12-23 before any real learning run.)
          Between the starts, step_10c_table.py takes the one with the lowest TRAINING error.
Written   outputs/step3/<set>_<condition>/<filter>_s<start>.json: numbers, learning curves, error of every validation and development-test
          launch at 0.2 / 0.5 / 1.0 s.  Only validation numbers are printed.  Finished files are skipped, so a stopped run can be repeated.

  python3 experiments/step_10b_learn.py --sets B --conds ideal --filters roll,slip+mu --starts 1 --n 70 --tag smoke     # quick test
  python3 experiments/step_10b_learn.py --sets A,B,C --minutes 110                                                      # everything, in parts
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root))
import slipkf as K
from dataset import CONDITIONS, apply_condition
from estimators.ekf_mu_batch import prepare
from sensing.camera import Pinhole

SETS = dict(A="raw_60hz_h3_f49_sq480_with_arm", B="raw_60hz_h3_f49_sq480_with_arm_mismatch", C="raw_60hz_c_dev")
CONDS = ["ideal", "noise", "all_real", "all_plane", "dropout_silent_noisy"]
FILTERS = {law + "+mu" * m + "+E" * e: (law == "slip", bool(m), bool(e)) for law in ("roll", "slip") for m in (0, 1) for e in (0, 1)}
HS3, BATCH, EVAL, SEED = (0.2, 0.5, 1.0), 70, 10, 20261223          # horizons, launches per batch, validation every EVAL steps
CLIP = 0.05                                             # longest gradient (m); usual length 0.01 - 0.03.  One chaotic bounce must not decide a step
SPLIT = json.loads((root / "split_500.json").read_text()); CAM = Pinhole(3.0, 49.0, 480, 480); GEO = K.geometry(1.22, (-0.041, 0.0, 0.143, 0.125))
LO, HI = (np.array([math.log(v[i]) if v[0] else v[i] for v in K.SPEC.values()]) for i in (2, 3)); SCALE = np.array([1.0 if v[0] else dict(k=0.17, beta=0.05, c_t=0.27, s_m=0.33).get(k, 0.26) for k, v in K.SPEC.items()])


def load(s, cond, n):
    """n random training launches (always the same ones) and all validation and development-test launches of set s, seen through one camera
    condition (camera-noise seed 1000 + launch, as for all filters).  Returns the data for learning (0.5 s), for scoring (3 horizons), and the
    positions of the three parts in them."""
    tr = [int(i) for i in np.random.default_rng(SEED).permutation(SPLIT["train"])[:n]]; ids = tr + SPLIT["val"] + SPLIT["test"]; a, b = len(tr), len(tr) + len(SPLIT["val"])
    R = [apply_condition(CAM, np.load(root / "outputs" / SETS[s] / f"launch_{i:04d}.npz"), CONDITIONS[cond], 1000 + i) for i in ids]
    return K.make_data(R, (0.5,), prepare), K.make_data(R, HS3, prepare), np.arange(a), np.arange(a, b), np.arange(b, len(ids))


def start(j):
    """Start values: j = 0 generic, else changed at random (log numbers by a factor exp(N(0, 0.3)), linear ones by N(0, 0.3 SCALE))."""
    v = np.array([math.log(x[1]) if x[0] else x[1] for x in K.SPEC.values()])
    return np.clip(v + (np.random.default_rng([SEED, j]).normal(0, 0.3, len(v)) * SCALE if j else 0.0), LO, HI)


def learn(D, tr, va, f, j, steps, lr, threads):
    slip = FILTERS[f][0]; on = np.isin(K.NAMES, K.active(*FILTERS[f])); B = [tr[i:i + BATCH] for i in range(0, len(tr) - BATCH + 1, BATCH)]
    err = lambda v, ids: float(np.nanmean(K.launch_rms(K.to_params(v, on), D, GEO, slip, ids=ids, threads=threads)[:, 0]))
    v = start(j); m = s = np.zeros(len(v)); T, V, bad = [], [(0, err(v, va))], 0
    for i in range(steps):
        if i % len(B) == 0: order = np.random.default_rng([SEED, j, i // len(B)]).permutation(len(B))
        l, g = K.loss_grad(v, on, D, GEO, slip, ids=B[order[i % len(B)]], threads=threads); g = g * SCALE; T.append(float(l))
        if not (np.isfinite(l) and np.isfinite(g).all()): bad += 1; g = np.zeros(len(v))
        g = g / max(1.0, np.linalg.norm(g) / CLIP); m, s = 0.9 * m + 0.1 * g, 0.98 * s + 0.02 * g * g; a = lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * i / steps)))
        v = np.clip(v - a * SCALE * (m / (1 - 0.9 ** (i + 1))) / (np.sqrt(s / (1 - 0.98 ** (i + 1))) + 1e-6), LO, HI)
        if (i + 1) % EVAL == 0 or i + 1 == steps: V.append((i + 1, err(v, va)))                    # only for the record
    return v, on, dict(train_error=err(v, tr), train=T, val=V, skipped_steps=bad, at_bound=[k for k, x, a, b, o in zip(K.NAMES, v, LO, HI, on) if o and min(x - a, b - x) < 1e-3 * (b - a)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", default="A,B,C"); ap.add_argument("--conds", default=",".join(CONDS)); ap.add_argument("--filters", default=",".join(FILTERS))
    ap.add_argument("--starts", type=int, default=3); ap.add_argument("--steps", type=int, default=200); ap.add_argument("--n", type=int, default=350); ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--minutes", type=float, default=1e6, help="start no new learning run after this time"); ap.add_argument("--tag", default="")
    a = ap.parse_args(); want = a.filters.split(","); assert set(want) <= set(FILTERS), f"filters: {list(FILTERS)}"; t0 = time.time(); left = 0
    for s in a.sets.split(","):
        for c in a.conds.split(","):
            out = root / "outputs" / ("step3" + (f"_{a.tag}" if a.tag else "")) / f"{s}_{c}"; todo = [(f, j) for j in range(a.starts) for f in want if not (out / f"{f}_s{j}.json").exists()]
            if not todo or time.time() - t0 > 60 * a.minutes: left += len(todo); continue
            out.mkdir(parents=True, exist_ok=True); D, D3, tr, va, te = load(s, c, a.n)
            for f, j in todo:
                if time.time() - t0 > 60 * a.minutes: left += 1; continue
                t = time.time(); v, on, r = learn(D, tr, va, f, j, a.steps, a.lr, a.threads); th = K.to_params(v, on); e = 1000 * K.launch_rms(th, D3, GEO, FILTERS[f][0], threads=a.threads); q = np.nanmean(e[va], 0)
                r.update(set=s, cond=c, filter=f, start=j, steps=a.steps, n_train=a.n, lr=a.lr, seconds=time.time() - t, numbers={k: float(th[k]) for k, o in zip(K.NAMES, on) if o}, horizons=HS3,
                         val_ids=SPLIT["val"], val_mm=e[va].tolist(), test_ids=SPLIT["test"], test_mm=e[te].tolist())
                tmp = out / f"{f}_s{j}.tmp"; tmp.write_text(json.dumps(r)); tmp.rename(out / f"{f}_s{j}.json")
                print(f"[{s} {c}] {f:9s} start {j}: VAL h0.5 {1000 * r['val'][0][1]:6.1f} -> {q[1]:6.1f} mm (h0.2 {q[0]:5.1f}, h1.0 {q[2]:6.1f}), training error {1000 * r['train_error']:.1f}, "
                      f"skipped {r['skipped_steps']}, at bound {r['at_bound']}, {r['seconds']:.0f} s", flush=True)
    print(f"stopped after {(time.time() - t0) / 60:.1f} min, {left} learning runs left", flush=True)


if __name__ == "__main__":
    main()
