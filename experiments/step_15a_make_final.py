#!/usr/bin/env python3
"""Step 8: fresh launches for the final test (test v2), simulators A, B, C, D.  The same code as for the development data, only the seeds are new.

Seed rule of Amendment 2 (docs/frozen_protocol.md, section 7).  Sets: A = 1, B = 2, C = 3, D = 4.  For set s everything comes from
np.random.SeedSequence([20270110, s, stream]), stream 0 = launches, 1 = physics parameters, 2 = shuffled order.  So every set has its own launches.
Camera noise of launch i: seed 3 000 000 000 + 1 000 000 s + i (function noise_seed, used by step_15b_final_test.py and step_14a_catch.py); rehearsals 2 900 000 000 + ...

The name "final" works only after the freeze: docs/protocol_v2.md must contain the line "STATUS: FROZEN".  Every other name is a rehearsal and needs another --base.
  python3 experiments/step_15a_make_final.py check                                       with the old seeds 42 / 43 the script must repeat the development launches
  python3 experiments/step_15a_make_final.py truth  --name dry --base 7 --only 0,1,2      motion in C, launch list for D (project environment)
  ~/.venvs/pooltool/bin/python experiments/step_15a_make_final.py truth_d --name dry [--only 0,1,2]      motion in D (pooltool environment)
  python3 experiments/step_15a_make_final.py render --name dry --base 7 --sets A,B,C,D [--only 0,1,2] [--workers 1]
Output: outputs/launches_d_<name>.npz, outputs/truth_{c,d}_<name>, outputs/raw_60hz_{a,b,c,d}_<name>.  Resumable (existing files are skipped)."""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]; N = 500


BASE, NUMBER = 20270110, dict(A=1, B=2, C=3, D=4)


def noise_seed(name, s): return (3_000_000_000 if name == "final" else 2_900_000_000) + 1_000_000 * NUMBER[s]             # camera noise of launch i: this number + i


def frozen(): p = root / "docs" / "protocol_v2.md"; return p.exists() and "STATUS: FROZEN" in p.read_text().splitlines()


def guard(packages=True):
    """The final launches exist only after the freeze and with unchanged files."""
    from step_15c_freeze import verify
    assert frozen(), "the protocol is not frozen yet: no final launches"; bad = verify(packages); assert not bad, f"changed after the freeze: {bad}"


def complete(name, s):
    """Numbers of the recorded launches of set s; stops when a recording is missing (D: except the launches that pooltool could not compute, truth_d stores them)."""
    have = sorted(int(p.stem[-4:]) for p in (root / "outputs" / f"raw_60hz_{s.lower()}_{name}").glob("launch_????.npz")); f = root / "outputs" / f"truth_d_{name}" / "failed.json"; assert s != "D" or f.exists(), "truth_d has not finished"; failed = [x[0] for x in json.loads(f.read_text())] if s == "D" else []
    miss = sorted(set(range(N)) - set(have) - set(failed)); assert not miss, f"set {s}: {len(miss)} recordings are missing, e.g. {miss[:5]}"; return have


def base_of(a):
    if a.name == "final": guard(); return BASE
    assert a.base not in (None, BASE), "a rehearsal needs its own --base"; return a.base


def make(s, rng, rng_phys, rng_floor):
    """The 500 launches of set s.  D: the numbers of B plus the floor restitution of C."""
    import mujoco, sim_c
    from arena_sim import Arena
    from launches import LaunchRanges, sample_launches, with_mismatch
    X = sample_launches(rng, Arena(mujoco.MjModel.from_xml_path(str(root / "scenes" / "arena.xml"))), k=10)
    if s == "A":
        if rng_phys is not None:                              # rule: physics from stream 1 (the development set took deceleration and restitution from the launch stream)
            for l in X: l.mu, l.e = float(rng_phys.uniform(*LaunchRanges.mu)), float(rng_phys.uniform(*LaunchRanges.e))
        return X
    if s == "C": return sim_c.with_physics_c(X, rng_phys, rng_floor)
    X = with_mismatch(X, rng_phys)
    if s == "D":
        for l in X: l.phys.e_floor = float(rng_floor.uniform(*sim_c.E_FLOOR_ASK))
    return X


def fresh(s, base):
    """Launches of set s after the rule of Amendment 2.  C and D take the floor restitution after all other numbers from the same stream 1."""
    g = lambda k: np.random.default_rng(np.random.SeedSequence([base, NUMBER[s], k])); ph = g(1); X = make(s, g(0), ph, ph); return [X[i] for i in g(2).permutation(N)]


def list_d(X): return {k: [getattr(l, k) for l in X] for k in ("p0", "v0")} | {k: [getattr(l.phys, k) for l in X] for k in ("slip0", "mu_s", "a0", "e_wall", "mu_w", "e_floor")}


def pick(a): return [int(x) for x in a.only.split(",")] if a.only else list(range(N))


def run(f, jobs, workers, what, **kw):
    print(f"{len(jobs)} launches: {what} ({workers} workers)", flush=True); t0 = time.time()
    with Pool(workers, **kw) as pool:
        for n, _ in enumerate(pool.imap_unordered(f, jobs), 1):
            if n % 25 == 0 or n == len(jobs): t = time.time() - t0; print(f"  {n}/{len(jobs)}  {t / 60:.1f} min, about {t / n * (len(jobs) - n) / 60:.0f} min left", flush=True)


def truth(a):
    from step_9b_make_truth import job
    b = base_of(a); np.savez(root / "outputs" / f"launches_d_{a.name}.npz", **list_d(fresh("D", b))); X = fresh("C", b); out = root / "outputs" / f"truth_c_{a.name}"; out.mkdir(exist_ok=True); run(job, [(i, X[i], out) for i in pick(a) if not (out / f"launch_{i:04d}.npz").exists()], a.workers, "motion in C")


def truth_d(a):
    """Runs in the pooltool environment: no project modules except step_9d."""
    import step_9d_make_truth_pooltool as P
    z = np.load(root / "outputs" / f"launches_d_{a.name}.npz"); L = {k: z[k] for k in z.files}; out = root / "outputs" / f"truth_d_{a.name}"; out.mkdir(exist_ok=True); bad = []; t0 = time.time()
    for i in pick(a):
        f = out / f"launch_{i:04d}.npz"
        if f.exists(): continue
        q = {k: v[i] for k, v in L.items()}
        try: o = P.simulate(**q)
        except Exception as e: bad.append((i, type(e).__name__, str(e)[:120])); continue
        P.save(f, q, o)
    if not a.only: (out / "failed.json").write_text(json.dumps(bad))
    print(f"motion in D: {len(list(out.glob('launch_????.npz')))} files, failed launches: {bad}, {time.time() - t0:.0f} s")


def _init_ab(kind): import step_5a_render_final_test as F; F._init("mismatch" if kind == "B" else "matched")


def _job_ab(j): import step_5a_render_final_test as F; return F._render(j)


def render(a):
    import step_9c_render_truth as V
    b = base_of(a)                                                                # the lock of the final test comes first
    for s in a.sets.split(","):
        out = root / "outputs" / f"raw_60hz_{s.lower()}_{a.name}"; out.mkdir(exist_ok=True); todo = [i for i in pick(a) if not (out / f"launch_{i:04d}.npz").exists()]
        if s in "AB": X = fresh(s, b); run(_job_ab, [(i, X[i], out) for i in todo], a.workers, f"recordings of {s}", initializer=_init_ab, initargs=(s,))
        else: src = root / "outputs" / f"truth_{s.lower()}_{a.name}"; run(V._job, [(src / f"launch_{i:04d}.npz", out) for i in todo if (src / f"launch_{i:04d}.npz").exists()], a.workers, f"recordings of {s}", initializer=V._init, initargs=("arena" if s == "C" else "arena_no_arm",))


def check(a):
    """With the seeds of the development data the same functions must give the development launches; then a look at the fresh ones of a rehearsal."""
    same = lambda x, y: np.allclose(np.asarray(x, float), np.asarray(y, float), rtol=0, atol=1e-12); g = np.random.default_rng
    for s, d in (("A", "raw_60hz_h3_f49_sq480_with_arm"), ("B", "raw_60hz_h3_f49_sq480_with_arm_mismatch"), ("C", "raw_60hz_c_dev")):
        X = make(s, g(42), None if s == "A" else g(43), g([43, 1])); n = 0
        for i in range(N): z, l = np.load(root / "outputs" / d / f"launch_{i:04d}.npz"), X[i]; n += same(z["p0"], l.p0) and same(z["v0"], l.v0) and (same(z["mu"], l.mu) and same(z["e"], l.e) if s == "A" else all(same(z[f"phys_{k}"], v) for k, v in l.phys.__dict__.items()))
        print(f"  {s}: {n} of {N} launches are the same as in {d}")
    z = np.load(root / "outputs" / "launches_d_dev.npz"); D = list_d(make("D", g(42), g(43), g([43, 1]))); print(f"  D: launch list the same as launches_d_dev.npz: {all(same(z[k], D[k]) for k in z.files)}")
    F = {s: fresh(s, 7) for s in "ABCD"}; v = lambda s: np.array([l.v0 for l in F[s]])
    for s in "ABCD": u = np.linalg.norm(v(s), axis=1); q = np.array([l.mu if s == "A" else l.phys.mu_s for l in F[s]]); print(f"  rehearsal {s}: speeds {u.min():.1f} to {u.max():.1f} m/s, 10 of each: {all((np.isclose(u, x)).sum() == 10 for x in np.arange(1, 51) / 10)}, first five {u[:5].round(1)}, {'deceleration' if s == 'A' else 'floor friction'} {q.min():.2f} to {q.max():.2f}, median {np.median(q):.2f}")
    print(f"  the sets have different launches: {all(not np.isclose(v(a), v(b)).all(1).any() for a, b in ('AB', 'AC', 'AD', 'BC', 'BD', 'CD'))}; the same call again gives the same launches: {all(same(x.v0, y.v0) and same(x.phys.mu_s, y.phys.mu_s) for x, y in zip(F['C'], fresh('C', 7)))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=("check", "truth", "truth_d", "render")); ap.add_argument("--name", default="dry"); ap.add_argument("--base", type=int); ap.add_argument("--only", default=""); ap.add_argument("--sets", default="A,B,C,D"); ap.add_argument("--workers", type=int, default=1); a = ap.parse_args()
    if a.what == "truth_d" and a.name == "final": guard(packages=False)          # another environment: its packages are checked by the other scripts
    dict(check=check, truth=truth, truth_d=truth_d, render=render)[a.what](a)
