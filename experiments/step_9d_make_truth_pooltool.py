#!/usr/bin/env python3
"""Simulator D (plan 2026-12-23, step 2): pooltool 1.0.1, a published billiards simulator (Kiefl, JOSS 2024, Apache-2.0).  Physics only.

pooltool's DEFAULT 3-D engine is used unchanged: Stronge compliant frictional impact at the cushion, sliding / rolling / spinning / airborne
motion, ball-table bounces.  We change only the table size (2.5 x 2.5 m, no pockets; cushion height and nose stay at the package default)
and the ball (our mass, radius and per-launch friction and restitution values).  D has no arm box and no tilt.

Two environments (pooltool needs a newer scipy than the project):
  python3 experiments/step_9d_make_truth_pooltool.py params                                  # project env: writes outputs/launches_d_dev.npz
  ~/.venvs/pooltool/bin/python experiments/step_9d_make_truth_pooltool.py run [--every 1]    # pooltool env: outputs/truth_d_dev/launch_XXXX.npz
  ~/.venvs/pooltool/bin/python experiments/step_9d_make_truth_pooltool.py check              # pooltool env: sliding, rolling and cushion against theory
The PyPI name is "pooltool-billiards"; the package called "pooltool" is an unrelated blockchain tool.
pooltool also imports its 3-D viewer (panda3d; the pinned version is not on PyPI).  The physics does not use it.  Our environment has all
physics dependencies but not the viewer, and `no_viewer` puts empty stand-ins in its place; pooltool's own files are not changed.
Launches and physics draws are those of the development data of physics B (seeds 42, 43), so B, C and D are paired by launch.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]
G, R, MASS, HALF, DT, T = 9.81, 0.03, 0.1, 1.25, 0.002, 10.0
SIDE = {"3": (0, -1), "12": (0, 1), "9": (1, 1), "18": (1, -1)}      # pooltool's cushion names -> (axis, side)


def no_viewer():
    """Empty stand-ins for the viewer packages, only if they are not installed."""
    import importlib.abc, importlib.machinery, importlib.util, types
    from abc import ABCMeta
    names = ("panda3d", "direct", "simplepbr", "gltf")
    if importlib.util.find_spec("panda3d") is not None: return

    class Meta(ABCMeta):
        def __getattr__(cls, n):
            if n.startswith("_"): raise AttributeError(n)
            return _new(n)

    def _get(self, n):                                      # any attribute of a stand-in object is again a stand-in object
        if n.startswith("_"): raise AttributeError(n)
        return _new(n)()

    def _new(n): return Meta(n, (), {"__init__": lambda self, *a, **k: None, "__call__": lambda self, *a, **k: _new(n)(), "__getattr__": _get, "__module__": "no_viewer"})

    class Mod(types.ModuleType):
        __path__ = []

        def __getattr__(self, n):
            if n.startswith("__"): raise AttributeError(n)
            c = _new(n); setattr(self, n, c); return c

    class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path=None, target=None):
            return importlib.machinery.ModuleSpec(name, self, is_package=True) if name.split(".")[0] in names else None

        def create_module(self, spec): return Mod(spec.name)

        def exec_module(self, module): pass

    sys.meta_path.append(Finder())


def params():
    sys.path.insert(0, str(root)); import mujoco, sim_c
    from arena_sim import Arena
    from launches import sample_launches, with_mismatch
    arena = Arena(mujoco.MjModel.from_xml_path(str(root / "scenes" / "arena.xml")))
    base = sample_launches(np.random.default_rng(42), arena, k=10)
    B = with_mismatch(base, np.random.default_rng(43)); C = sim_c.with_physics_c(base, np.random.default_rng(43), np.random.default_rng([43, 1]))
    f = root / "outputs" / "launches_d_dev.npz"
    np.savez(f, p0=[l.p0 for l in B], v0=[l.v0 for l in B], slip0=[l.phys.slip0 for l in B], mu_s=[l.phys.mu_s for l in B], a0=[l.phys.a0 for l in B],
             e_wall=[l.phys.e_wall for l in B], mu_w=[l.phys.mu_w for l in B], e_floor=[l.phys.e_floor for l in C]); print(f"{len(B)} launches -> {f}")


def simulate(p0, v0, slip0, mu_s, a0, e_wall, mu_w, e_floor, T=T):
    if "pooltool" not in sys.modules: no_viewer()
    import pooltool as pt
    from pooltool.evolution.engine import SimulationEngine
    from pooltool.physics.resolve.resolver import default_resolver
    global _engine
    try: _engine
    except NameError: _engine = SimulationEngine(is_3d=True, resolver=default_resolver())      # the package default, not a user config file
    specs = pt.objects.BilliardTableSpecs(l=2 * HALF, w=2 * HALF)
    ball = pt.Ball.create("cue", m=MASS, R=R, u_s=mu_s, u_r=a0 / G, e_c=e_wall, f_c=mu_w, e_t=e_floor, g=G)
    w = (1.0 - slip0) * np.array([-v0[1], v0[0], 0.0]) / R
    ball.state = pt.objects.BallState(np.array([[p0[0] + HALF, p0[1] + HALF, R], [v0[0], v0[1], 0.0], w]), pt.constants.sliding)
    s = pt.System(cue=pt.Cue(cue_ball_id="cue"), table=pt.Table.from_table_specs(specs), balls={"cue": ball})
    pt.simulate(s, engine=_engine, inplace=True, t_final=T); pt.continuize(s, dt=DT, inplace=True)
    rvw, state, t = s.balls["cue"].history_cts.vectorize(); n = int(round(T / DT)); k = np.minimum(np.arange(1, n + 1), len(t) - 1)
    hits = [(e.time, *SIDE[e.ids[1]], 0) for e in s.events if e.event_type == pt.EventType.BALL_LINEAR_CUSHION and e.time <= T]
    p = rvw[k, 0] - np.array([HALF, HALF, 0.0]); v, w = rvw[k, 1].copy(), rvw[k, 2].copy()
    if len(t) - 1 < n: v[len(t) - 1:], w[len(t) - 1:] = 0.0, 0.0     # after the last event the ball rests
    return dict(t=np.arange(1, n + 1) * DT, pos=p, vel=v, spin=w, bounces=np.array(hits, float).reshape(-1, 4), state=state[k].astype(np.int8))


def save(f, a, o):
    """File f of one launch: parameters a, motion o."""
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez_compressed(tmp, t_phys=o["t"].astype(np.float32), pos3=o["pos"].astype(np.float32), vel3=o["vel"].astype(np.float32), spin=o["spin"].astype(np.float32),
                        bounces=o["bounces"], state=o["state"], p0=a["p0"], v0=a["v0"], phys_tilt=np.zeros(2), **{f"phys_{k}": v for k, v in a.items() if k not in ("p0", "v0")})
    tmp.rename(f)


def run(every):
    z = np.load(root / "outputs" / "launches_d_dev.npz"); L = {k: z[k] for k in z.files}; out = root / "outputs" / "truth_d_dev"; out.mkdir(exist_ok=True)
    t0 = time.time(); bad = []
    for i in range(0, len(L["p0"]), every):
        f = out / f"launch_{i:04d}.npz"
        if f.exists(): continue
        a = {k: v[i] for k, v in L.items()}
        try: o = simulate(**a)
        except Exception as e: bad.append((i, type(e).__name__, str(e)[:120])); continue
        save(f, a, o)
    print(f"done in {time.time() - t0:.0f} s, files {len(list(out.glob('launch_????.npz')))}, failed launches: {bad}")


def check():
    def ok(n, got, want, tol, u=""): print(f"  {'ok  ' if abs(got - want) <= tol else 'FAIL'} {n:52s} {got:8.4f}  theory {want:8.4f} {u}"); return abs(got - want) <= tol
    r = []; base = dict(p0=(-1.1, 0.), mu_w=.2, e_floor=.5)
    for mu, a0 in ((.15, .1), (.4, .8)):
        o = simulate(v0=(2., 0.), slip0=1., mu_s=mu, a0=a0, e_wall=.8, T=.9, **base); slip = np.abs(o["vel"][:, 0] - R * o["spin"][:, 1]); n = int(np.argmax(slip < 1e-3))
        r += [ok(f"sliding deceleration, mu_s {mu}", (2. - o["vel"][n - 3, 0]) / o["t"][n - 3], mu * G, .01, "m/s2"), ok(f"time to re-roll, mu_s {mu}", o["t"][n], 2. / (3.5 * mu * G), .004, "s"),
              ok(f"rolling deceleration, a0 {a0}", (o["vel"][n + 5, 0] - o["vel"][n + 60, 0]) / (55 * DT), a0, .005, "m/s2")]
    print("  cushion, head-on, rolling ball, 2 m/s (cushion nose above the ball centre, so less than e_wall comes back):")
    for e in (.55, .75, .95):
        o = simulate(p0=(1.0, 0.), v0=(2., 0.), slip0=0., mu_s=.25, a0=.1, e_wall=e, mu_w=.2, e_floor=.5, T=.9); i = np.searchsorted(o["t"], o["bounces"][0, 0]); vi, vo = o["vel"][i - 1, 0], o["vel"][i + 1, 0]
        slip = np.hypot(o["vel"][i + 1:, 0] - R * o["spin"][i + 1:, 1], o["vel"][i + 1:, 1] + R * o["spin"][i + 1:, 0]); j = i + 1 + int(np.argmax(slip < 1e-3))
        print(f"    e_wall {e}: wall restitution {-vo / vi:.2f}, once rolling again {-o['vel'][j, 0] / vi:.2f} (law {(-5 * vo - 2 * R * o['spin'][i + 1, 1]) / 7 / vi:.2f}), slides {(j - i) * DT:.2f} s, hop {1000 * (o['pos'][:, 2].max() - R):.0f} mm")
    print(f"check: {sum(r)}/{len(r)} ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=("params", "run", "check")); ap.add_argument("--every", type=int, default=1); a = ap.parse_args()
    run(a.every) if a.what == "run" else params() if a.what == "params" else check()
