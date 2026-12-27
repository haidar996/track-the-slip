#!/usr/bin/env python3
"""Step 2 of the plan (2026-12-23): render stored true motion (step_9b / step_9d) with the locked camera (3 m, 49 deg, 480x480, 60 Hz).

Output files have the same keys as the data of physics A and B (dataset.record_raw), so every loader and filter works unchanged.
Extra keys: pos_z (ball height, m) and spin (rad/s).  The ball is drawn at its true height, also while it hops.

  python3 experiments/step_9c_render_truth.py --src truth_c_dev --out raw_60hz_c_dev                      # simulator C (scene with arm)
  python3 experiments/step_9c_render_truth.py --src truth_d_dev --out raw_60hz_d_dev --scene arena_no_arm # simulator D (no arm)
  python3 experiments/step_9c_render_truth.py --selftest                                                  # must reproduce stored B recordings
Resumable (existing files are skipped); at most 3 workers on this laptop.
"""
import argparse, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root))
HEIGHT, FOV, W, ROWS, FPS, DT = 3.0, 49.0, 480, 480, 60.0, 0.002           # camera_settings_locked.yaml; time grid of the truth
_w = {}


def _init(scene):
    import mujoco
    from sensing.camera import DepthCamera
    m = mujoco.MjModel.from_xml_path(str(root / "scenes" / f"{scene}.xml"))
    _w.update(m=m, d=mujoco.MjData(m), cam=DepthCamera(m, HEIGHT, FOV, width=W, rows=ROWS), ball=m.body("ball").id)


def render(pos3, vel3, T=None):
    """Ideal detections (u, v, z) at 60 Hz of the motion pos3 (every 2 ms); frames are taken at the same steps as dataset.record_raw."""
    import mujoco
    m, d, cam = _w["m"], _w["d"], _w["cam"]; fr = {k: [] for k in ("frame_t", "uvz", "true_xy", "true_v")}; now = next_t = 0.0
    for i in range(len(pos3) if T is None else int(round(T / DT))):
        now += DT                                          # accumulated like MuJoCo's data.time
        if now >= next_t:
            d.qpos[:2] = pos3[i, :2]; m.body_pos[_w["ball"], 2] = pos3[i, 2]; mujoco.mj_forward(m, d)
            parts = cam.measure_parts(d)
            fr["frame_t"].append(now); fr["uvz"].append(np.full(3, np.nan) if parts is None else np.array(parts))
            fr["true_xy"].append(np.array(pos3[i, :2], float)); fr["true_v"].append(np.array(vel3[i, :2], float)); next_t += 1.0 / FPS
    return {k: np.array(v) for k, v in fr.items()}


def _job(a):
    f, out = a; z = np.load(f); p, v = z["pos3"], z["vel3"]; tmp = out / f"{f.stem}.tmp.npz"
    np.savez_compressed(tmp, t_phys=z["t_phys"], pos=p[:, :2], vel=v[:, :2], pos_z=p[:, 2], spin=z["spin"], bounces=z["bounces"], **render(p, v),
                        p0=z["p0"], v0=z["v0"], mu=np.nan, e=np.nan, fps=FPS, T=len(p) * DT, cam_height=HEIGHT, cam_fovy=FOV, cam_w=W, cam_rows=ROWS,
                        **{k: z[k] for k in z.files if k.startswith("phys_")})
    tmp.rename(out / f.name); return f.name


def selftest():
    _init("arena")
    for i in (60, 333, 488):
        z = np.load(root / "outputs" / "raw_60hz_h3_f49_sq480_with_arm_mismatch" / f"launch_{i:04d}.npz"); n = 750
        p = np.c_[z["pos"][:n], np.full(n, 0.03)]; v = np.c_[z["vel"][:n], np.zeros(n)]; o = render(p, v); k = len(o["frame_t"])
        du = np.nanmax(np.abs(o["uvz"] - z["uvz"][:k]), 0); print(f"B launch {i}: {k} frames, frame times equal {np.array_equal(o['frame_t'], z['frame_t'][:k])}, "
              f"largest difference u {du[0]:.4f} px, v {du[1]:.4f} px, depth {1000 * du[2]:.4f} mm, same missing frames {np.array_equal(np.isnan(o['uvz']), np.isnan(z['uvz'][:k]))}")
    r = _w["cam"]; e = []                                  # a hopping ball: position error of the ideal detection at several heights
    for h in (0.03, 0.06, 0.12):
        g = np.array([(x, y, h) for x in (-1.1, -.6, .5, 1.1) for y in (-1.1, .7, 1.1)]); o = render(np.repeat(g, 9, 0), np.zeros((len(g) * 9, 3)))
        x = np.array([r.back_project(*q) for q in o["uvz"]]); e.append(1000 * np.linalg.norm(x - o["true_xy"], axis=1).max())
    print("largest position error of the ideal camera at ball height 30 / 60 / 120 mm:", " / ".join(f"{y:.1f}" for y in e), "mm")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src"); ap.add_argument("--out"); ap.add_argument("--scene", default="arena")
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--only", default="", help="comma list of launch numbers"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: return selftest()
    out = root / "outputs" / a.out; out.mkdir(parents=True, exist_ok=True); only = {int(x) for x in a.only.split(",")} if a.only else None
    F = [f for f in sorted((root / "outputs" / a.src).glob("launch_????.npz")) if not (out / f.name).exists() and (only is None or int(f.stem[-4:]) in only)]
    print(f"{len(F)} launches to render -> {out} ({a.workers} workers)", flush=True); t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.scene,)) as pool:
        for n, _ in enumerate(pool.imap_unordered(_job, [(f, out) for f in F]), 1):
            if n % 10 == 0 or n == len(F):
                el = time.time() - t0; print(f"  {n}/{len(F)}  {el / 60:.1f} min, ~{el / n * (len(F) - n) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
