#!/usr/bin/env python3
"""Step 6, extra (2026-12-24): what if the ball is not solid?  The slip law of our filter uses the inertia of a solid sphere, 2/5 m r^2: a ball that is thrown
without spin starts to roll at 5/7 = 0.71 of its speed.  RoboCup teams measured only 0.58 to 0.60 with real golf balls on their carpet (TIGERs Mannheim 2026,
section 2.1).  Here simulator C gets a HOLLOW ball (thin shell, 2/3 m r^2: it rolls at 3/5 = 0.60 of its speed, or a little less with rolling resistance).  Launches, friction, restitution and rolling
resistance are the same as in C.  The filters use the numbers learned on B with solid balls; nothing is learned again.
  check   inertia 2/5 written by hand must repeat the recorded motion of C, and a filter core with "1 / 0.4" must repeat the normal core
  make    motion of the hollow ball and computed detections (step_9f) for hollow and solid ball, development-test launches -> outputs/step6_ball/<ball>/
  table   error of all methods for both balls; "knows it" = the slip filter with the inertia of the hollow ball (a changed copy of slipkf_core.cpp in outputs/)
  curve   error of the slip filter against the inertia that it assumes: how exactly must it be known?
Computed detections: the arm of the recording never hides the ball, so the solid ball has slightly smaller errors here than in the tables of step 4."""
import ctypes, sys, time, types
from multiprocessing import Pool
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]; ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
OUT, TRUTH, REC = root / "outputs" / "step6_ball", root / "outputs" / "truth_c_dev", root / "outputs" / "raw_60hz_c_dev"; BALL = dict(solid=2 / 5, hollow=2 / 3)


def change(text, pairs):
    for a, b, n in pairs: assert text.count(a) == n, (a, text.count(a)); text = text.replace(a, b)
    return text


def simulator(beta):
    """sim_c.py with the inertia beta m r^2 (for MuJoCo and for the rolling resistance); nothing else is changed."""
    m = types.ModuleType(f"sim_c_{beta:.3f}"); sys.modules[m.__name__] = m; i = "{INERTIA * mass * r * r}"
    exec(change((root / "sim_c.py").read_text(), [("G, INERTIA = 9.81, 0.4", f"G, INERTIA = 9.81, {beta!r}", 1),
        ('<geom name="ball" type="sphere" size="{r}" mass="{mass}" {off}/>', f'<inertial pos="0 0 0" mass="{{mass}}" diaginertia="{i} {i} {i}"/><geom name="ball" type="sphere" size="{{r}}" mass="0" {{off}}/>', 1)]), m.__dict__); return m


def core(beta):
    """slipkf_core.cpp for the inertia beta m r^2 (IB = 1 / beta, set while running): 3.5 -> 1 + IB, 2.5 -> IB, 2 / 7 -> 1 / (1 + IB), 1 / 7 -> half of it."""
    import slipkf as K, subprocess
    s = change((root / "slipkf_core.cpp").read_text(), [("constexpr double G = 9.81;", 'constexpr double G = 9.81; static double IB = 2.5; extern "C" void set_inertia(double beta) { IB = 1.0 / beta; }', 1), ("(mg * 3.5)", "(mg * (1.0 + IB))", 1), ("(2.5 * h)", "(IB * h)", 2), ("(1.0 / 7.0)", "(0.5 / (1.0 + IB))", 2), ("(1.0 / 3.5)", "(1.0 / (1.0 + IB))", 2),
        ("f(2.0 / 7.0)", "f(1.0 / (1.0 + IB))", 1), ("(2.0 / 7.0)", "(1.0 / (1.0 + IB))", 1), ("(2.5 * my)", "(IB * my)", 1), ("(2.5 * mx)", "(IB * mx)", 1), ("jt * 2.5", "jt * IB", 1)])
    OUT.mkdir(exist_ok=True); p = OUT / "core_inertia.cpp"; so = p.with_suffix(".so")
    if not so.exists() or p.read_text() != s: p.write_text(s); subprocess.run(["g++", *K.FLAGS, "-o", str(so), str(p)], check=True)
    lib = ctypes.CDLL(str(so)); lib.set_inertia(ctypes.c_double(beta)); return lib


def motion(a):
    beta, i, sec = a; from launches import Launch
    M = simulator(beta); z = np.load(TRUTH / f"launch_{i:04d}.npz"); ph = M.PhysicsC(**{k: (tuple(z[f"phys_{k}"]) if k == "tilt" else float(z[f"phys_{k}"])) for k in M.PhysicsC.__dataclass_fields__}); o = M.simulate(Launch(z["p0"], z["v0"], float("nan"), float("nan"), ph), T=sec); return i, o


def record(ball, i, t, P, V, W, H):
    from step_9f_make_d_records import detect, shift
    c = np.load(REC / f"launch_{i:04d}.npz"); ft = c["frame_t"]; at = np.stack([np.interp(ft, t, P[:, j]) for j in range(3)], 1); u = []
    for j, p in enumerate(at): u.append(u[-1] if j and (p == at[j - 1]).all() else detect(p))
    f = OUT / ball / f"launch_{i:04d}.npz"; tmp = f.with_suffix(".tmp.npz"); f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tmp, t_phys=t, pos=P[:, :2], vel=V[:, :2], pos_z=P[:, 2], spin=W, bounces=H, frame_t=ft, uvz=np.array(u) + np.c_[shift(at[:, :2], i), np.zeros(len(at))], true_xy=at[:, :2], true_v=np.stack([np.interp(ft, t, V[:, j]) for j in (0, 1)], 1), p0=c["p0"], v0=c["v0"], mu=np.nan, e=np.nan,
                        **{k: c[k] for k in ("fps", "T", "cam_height", "cam_fovy", "cam_w", "cam_rows")}, **{k: c[k] for k in c.files if k.startswith("phys_")}); tmp.rename(f)


def make():
    import step_10b_learn as L
    t0 = time.time()
    for i in L.SPLIT["test"]:
        if not (OUT / "solid" / f"launch_{i:04d}.npz").exists(): z = np.load(TRUTH / f"launch_{i:04d}.npz"); record("solid", i, z["t_phys"], z["pos3"], z["vel3"], z["spin"], z["bounces"])
    print(f"solid ball: recorded motion of C, {time.time() - t0:.0f} s", flush=True); todo = [(BALL["hollow"], i, 10.0) for i in L.SPLIT["test"] if not (OUT / "hollow" / f"launch_{i:04d}.npz").exists()]
    with Pool(2) as pool:
        for n, (i, o) in enumerate(pool.imap_unordered(motion, todo), 1):
            record("hollow", i, o["t"], o["pos"], o["vel"], o["spin"], o["bounces"])
            if n % 15 == 0 or n == len(todo): print(f"hollow ball: {n}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)


def check():
    import slipkf as K, step_10b_learn as L, step_11f_residual as R
    for i in (300, 355): _, o = motion((BALL["solid"], i, 3.0)); z = np.load(TRUTH / f"launch_{i:04d}.npz"); n = len(o["t"]); print(f"launch {i}, 3 s, inertia 2/5 by hand against C: largest difference {1000 * np.abs(o['pos'] - z['pos3'][:n]).max():.1e} mm, spin {np.abs(o['spin'] - z['spin'][:n]).max():.1e} rad/s")
    import dataclasses; from launches import Launch; z = np.load(TRUTH / "launch_0300.npz")
    for ball, beta in BALL.items():                                                # a ball thrown without spin on a level floor: at which share of its speed does it start to roll (slip below 1 %)?
        M = simulator(beta); ph = M.PhysicsC(**{k: (tuple(z[f"phys_{k}"]) if k == "tilt" else float(z[f"phys_{k}"])) for k in M.PhysicsC.__dataclass_fields__})
        for name, a0, k in ((f"rolling resistance of launch 300 ({ph.a0:.2f} m/s^2)", ph.a0, ph.k), ("almost no rolling resistance", 1e-4, 0.0)):
            o = M.simulate(Launch(np.array([-0.6, 0.8]), np.array([1.2, 0.0]), float("nan"), float("nan"), dataclasses.replace(ph, slip0=1.0, mu_s=0.3, tilt=(0.0, 0.0), a0=a0, k=k)), T=0.45)
            v, w = np.hypot(o["vel"][:, 0], o["vel"][:, 1]), 0.03 * np.hypot(o["spin"][:, 0], o["spin"][:, 1]); i = int(np.argmax(np.abs(v - w) < 0.01 * v[0])); print(f"{ball} ball, {name}: rolls after {o['t'][i]:.2f} s at {v[i] / v[0]:.3f} of its speed (law without resistance: {1 / (1 + beta):.3f})")
    D = K.make_data(R.records("C", "ideal", L.SPLIT["test"][:20]), L.HS3, L.prepare); q = R.pick("B", "ideal", "slip+mu")["numbers"]; a = K.launch_rms(q, D, L.GEO, True); old, K._core = K._core, core(BALL["solid"]); b = K.launch_rms(q, D, L.GEO, True); K._core = old; print(f"filter core with 1 / 0.4 against the normal core: largest difference {1000 * np.nanmax(np.abs(a - b)):.1e} mm")


def table():
    import step_11e_evaluate_all as EV
    from step_10c_table import boot
    L, K = EV.L, EV.K; L.SETS.update({b: f"step6_ball/{b}" for b in BALL}); M = ["roll+mu", "imm+mu", "knet", "res(roll+mu)", "slip+mu", "res(slip+mu)"]; g = lambda x: np.nanmean(np.array(x, float), 0)[:, 1]
    for c in ("ideal", "all_real"):
        print(f"\n{c}, learned on B (solid balls), 0.5 s error in mm (difference to the slip filter, 95 % interval)")
        for ball in BALL:
            rec = EV.R.records(ball, c, L.SPLIT["test"]); E = {m: g(e) for m, e in EV.evaluate("B", c, rec, M).items()}
            if ball == "hollow": q = EV.learned_filter("B", c, "slip+mu"); old, K._core = K._core, core(BALL["hollow"]); E["slip+mu, knows it"] = 1000 * K.launch_rms(q, K.make_data(rec, L.HS3, L.prepare), L.GEO, True)[:, 1]; K._core = old
            print(f"  {ball:6s} ball, {int(np.isfinite(E['slip+mu']).sum())} launches: " + "; ".join(f"{m} {np.nanmean(e):.1f}" + ("" if m == "slip+mu" else " ({:+.1f} [{:+.1f}, {:+.1f}])".format(*boot(e - E["slip+mu"]))) for m, e in E.items()), flush=True)


def curve():
    import step_11f_residual as R, step_10b_learn as L, slipkf as K
    from step_10c_table import boot
    L.SETS.update({b: f"step6_ball/{b}" for b in BALL}); B = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 2 / 3, 0.75); old = K._core; f = lambda x: np.nanmean(x)
    print("assumed inertia / (m r^2)".ljust(44) + "".join(f"{b:7.2f}" for b in B) + "   rolling filter\nrolling starts at this share of the speed".ljust(45) + "".join(f"{1 / (1 + b):7.2f}" for b in B))
    for ball in BALL:
        for c in ("ideal", "all_real"):
            D = K.make_data(R.records(ball, c, L.SPLIT["test"]), L.HS3, L.prepare); q, r = (R.pick("B", c, m)["numbers"] for m in ("slip+mu", "roll+mu")); roll = 1000 * K.launch_rms(r, D, L.GEO, False)[:, 1]; E = []
            for b in B: K._core = core(b); E.append(1000 * K.launch_rms(q, D, L.GEO, True)[:, 1]); K._core = old
            print(f"{ball} ball, {c}, 0.5 s error (mm)".ljust(44) + "".join(f"{f(e):7.1f}" for e in E) + f"   {f(roll):.1f}"); print("   minus rolling filter, upper end of 95 % int.".ljust(44) + "".join(f"{boot(e - roll)[2]:+7.1f}" for e in E), flush=True)


if __name__ == "__main__": dict(check=check, make=make, table=table, curve=curve)[ARGS[0]]()
