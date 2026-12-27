#!/usr/bin/env python3
"""Step 2 of the plan (2026-12-23): physics only.  True motion of the 500 development launches in simulator C, one file per launch.

Same launches (p0, v0: seed 42) and same physics draws (seed 43) as the development data of physics B, so B and C are paired by launch.
Rendering is a separate step (step_9c_render_truth.py) that reads these files.  Resumable: existing files are skipped.

  python3 experiments/step_9b_make_truth.py [--n 500] [--every 1] [--workers 3]      -> outputs/truth_c_dev/launch_XXXX.npz
"""
import argparse, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root))
SEED, SEED_PHYS = 42, 43                                 # development seeds; test v2 uses the rule of Amendment 2


def job(a):
    import sim_c
    i, launch, out = a; o = sim_c.simulate(launch); f = out / f"launch_{i:04d}.npz"; tmp = out / f"launch_{i:04d}.tmp.npz"
    np.savez_compressed(tmp, t_phys=o["t"].astype(np.float32), pos3=o["pos"].astype(np.float32), vel3=o["vel"].astype(np.float32),
                        spin=o["spin"].astype(np.float32), bounces=o["bounces"], p0=launch.p0, v0=launch.v0,
                        **{f"phys_{k}": np.asarray(v) for k, v in launch.phys.__dict__.items()})
    tmp.rename(f); return i


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=500); ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--workers", type=int, default=3); a = ap.parse_args()
    import mujoco, sim_c
    from arena_sim import Arena
    from launches import sample_launches
    arena = Arena(mujoco.MjModel.from_xml_path(str(root / "scenes" / "arena.xml")))
    L = sim_c.with_physics_c(sample_launches(np.random.default_rng(SEED), arena, k=10), np.random.default_rng(SEED_PHYS), np.random.default_rng([SEED_PHYS, 1]))
    out = root / "outputs" / "truth_c_dev"; out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, L[i], out) for i in range(0, a.n, a.every) if not (out / f"launch_{i:04d}.npz").exists()]
    t0 = time.time(); print(f"{len(jobs)} launches to simulate -> {out}", flush=True)
    with Pool(a.workers) as pool:
        for n, _ in enumerate(pool.imap_unordered(job, jobs), 1):
            if n % 50 == 0 or n == len(jobs): print(f"  {n}/{len(jobs)}  {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
