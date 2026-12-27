#!/usr/bin/env python3
"""Step 5 (plan 2026-12-23): one physics factor at a time.  Simulator B with single factors switched on or off; everything else as in B (same launches, same
parameter values).  The filters are learned again on every set with the code and settings of step 3, so no filter suffers from constants of another world.

Factors   slip     the ball is launched with slip (off: it rolls from the start)
          memory   the ball keeps its spin in a bounce, so it slides afterwards (off: it rolls again at once)
          wall     friction between the ball and the walls / the arm base (off: mu_w = 0)
          small    speed dependence of rolling resistance and restitution, tilt of the floor (off: k = beta = tilt = 0)
Sets      none; only_<factor>; no_<factor>; all (= B)
Camera    computed detections (step_9f_make_d_records.py), the arm never hides the ball.  "all" against the rendered set B shows what this changes.

  check                     "all" must repeat the recorded motion of B
  make  <set,set,...>       truth and detections -> outputs/step5_factors/<set>/launch_xxxx.npz (can be stopped and repeated)
  learn <set,set,...> <condition> [filters]   3 starts each -> outputs/step3_factors/F_<set>_<condition>/
  table <condition>         development-test error of the filters, effect of the slip law and of adaptive friction in every set"""
import json, sys, time
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
FACTORS = ("slip", "memory", "wall", "small"); SETS = {"none": (), **{f"only_{f}": (f,) for f in FACTORS}, **{f"no_{f}": tuple(g for g in FACTORS if g != f) for f in FACTORS}, "all": FACTORS}
SRC = root / "outputs" / "raw_60hz_h3_f49_sq480_with_arm_mismatch"; OUT = root / "outputs" / "step5_factors"


def world():
    import mujoco
    from arena_sim import MismatchArena
    class Arena(MismatchArena):
        memory = True
        def _impact(self, v, n, e0, ph):
            hit = float(v @ n) < 0; v = super()._impact(v, n, e0, ph)
            if hit and not self.memory: self._roll_spin(v); self.omega[2] = 0.0
            return v
    m = mujoco.MjModel.from_xml_path(str(root / "scenes" / "arena.xml")); return m, mujoco.MjData(m), Arena(m)


def simulate(w, r, on, T=5000):
    """Motion of launch file r (set B) with the factors `on`: position, velocity every 2 ms, bounces."""
    from arena_sim import MismatchPhysics
    m, d, A = w; g = lambda k: float(r[f"phys_{k}"]); small = "small" in on; A.memory = "memory" in on
    ph = MismatchPhysics(mu_s=g("mu_s"), a0=g("a0"), k=g("k") if small else 0.0, slip0=g("slip0") if "slip" in on else 0.0, e_wall=g("e_wall"), e_arm=g("e_arm"), beta=g("beta") if small else 0.0,
                         mu_w=g("mu_w") if "wall" in on else 0.0, tilt=tuple(float(x) for x in r["phys_tilt"]) if small else (0.0, 0.0))
    A.reset(d, r["p0"], r["v0"], ph); P, V, H, still = np.zeros((T, 2), np.float32), np.zeros((T, 2), np.float32), [], 0
    for i in range(T):
        H += [(d.time, *h) for h in A.step_mismatch(d, ph)]; P[i], V[i] = d.qpos[:2], d.qvel[:2]; still = still + 1 if not d.qvel[:2].any() else 0
        if still >= 50: P[i + 1:] = P[i]; break
    return P, V, np.array(H, float).reshape(-1, 4)


def make(names):
    from step_9f_make_d_records import detect, shift
    w = world()
    for name in names:
        out = OUT / name; out.mkdir(parents=True, exist_ok=True); t0 = time.time(); n = 0
        for i in range(500):
            f = out / f"launch_{i:04d}.npz"
            if f.exists(): continue
            r = np.load(SRC / f.name); P, V, H = simulate(w, r, SETS[name]); k = np.searchsorted(r["t_phys"], r["frame_t"] - 1e-4); at = np.c_[P[k], np.full(len(k), 0.03)]; u = []
            for j, p in enumerate(at): u.append(u[-1] if j and (p == at[j - 1]).all() else detect(p))
            tmp = out / f"launch_{i:04d}.tmp.npz"; n += 1
            np.savez_compressed(tmp, t_phys=r["t_phys"], pos=P, vel=V, bounces=H, frame_t=r["frame_t"], uvz=np.array(u) + np.c_[shift(at[:, :2], i), np.zeros(len(at))], true_xy=np.float64(P[k]), true_v=np.float64(V[k]), mu=np.nan, e=np.nan,
                                **{q: r[q] for q in ("p0", "v0", "fps", "T", "cam_height", "cam_fovy", "cam_w", "cam_rows")}, **{q: r[q] for q in r.files if q.startswith("phys_")}); tmp.rename(f)
        print(f"{name}: {n} launches made in {time.time() - t0:.0f} s", flush=True)


def check():
    w = world(); D = []
    for i in range(0, 500, 50):
        r = np.load(SRC / f"launch_{i:04d}.npz"); P, V, H = simulate(w, r, SETS["all"]); D.append((np.abs(P - r["pos"]).max(), np.abs(V - r["vel"]).max(), len(H) - len(r["bounces"])))
        k = np.searchsorted(r["t_phys"], r["frame_t"] - 1e-4); assert np.abs(P[k] - r["true_xy"]).max() < 1e-5
    D = np.array(D); print(f'"all" against the recorded set B, {len(D)} launches: largest difference {1000 * D[:, 0].max():.2g} mm, {1000 * D[:, 1].max():.2g} mm/s, bounces {int(np.abs(D[:, 2]).max())}')
    r = np.load(SRC / "launch_0300.npz"); print("launch 300, position after 1 s (mm):", {n: (1000 * simulate(w, r, on, 500)[0][-1]).round(0).tolist() for n, on in SETS.items()})


def learn(names, cond, filters="roll,roll+mu,slip,slip+mu"):
    keep, sys.argv = sys.argv, ["x", "--sets", ",".join(f"F_{n}" for n in names), "--conds", cond, "--filters", filters, "--threads", "1", "--tag", "factors"]
    import step_10b_learn as L
    L.SETS.update({f"F_{n}": f"step5_factors/{n}" for n in SETS}); L.main(); sys.argv = keep


def table(cond):
    from step_10c_table import boot
    def best(s, f, tag="_factors"):
        R = [json.loads(p.read_text()) for p in sorted((root / "outputs" / f"step3{tag}" / f"{s}_{cond}").glob(f"{f}_s*.json"))]
        return np.array(min(R, key=lambda r: r["train_error"])["test_mm"])[:, 1] if len(R) >= 3 else None
    txt = lambda x: f"{x[0]:+6.1f} [{x[1]:+6.1f}, {x[2]:+6.1f}]"; print(f"{cond}, development test, 0.5 s, mm.  Every filter is learned on the same set.\n{'set':12s} {'roll':>6s} {'roll+mu':>8s} {'slip':>6s} {'slip+mu':>8s}   slip law (with mu)        adaptive friction, rolling   adaptive friction, slip")
    for n in [*SETS, "B rendered"]:
        E = {f: best("B" if n == "B rendered" else f"F_{n}", f, "" if n == "B rendered" else "_factors") for f in ("roll", "roll+mu", "slip", "slip+mu")}
        if any(e is None for e in E.values()): print(f"{n:12s} not complete"); continue
        print(f"{n:12s} {np.nanmean(E['roll']):6.1f} {np.nanmean(E['roll+mu']):8.1f} {np.nanmean(E['slip']):6.1f} {np.nanmean(E['slip+mu']):8.1f}   {txt(boot(E['slip+mu'] - E['roll+mu']))}   {txt(boot(E['roll+mu'] - E['roll']))}      {txt(boot(E['slip+mu'] - E['slip']))}")


if __name__ == "__main__":
    a = sys.argv[1:]; names = (list(SETS) if a[1:] and a[1] == "every" else a[1].split(",")) if a[0] in ("make", "learn") else None
    {"check": check, "make": lambda: make(names), "learn": lambda: learn(names, *a[2:]), "table": lambda: table(a[1])}[a[0]]()
