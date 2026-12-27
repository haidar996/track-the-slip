"""Catch test with the new planner: all runs, and the table.  Rules: docs/protocol_v2_amendment_2.md.  Everything lies in outputs/catch_mppi/DATA (DATA = dev or final).
  python3 -B catch_run.py run DATA PLANNER_FOLDER [WORKERS]     library, launches, perfect knowledge on all launches, then every method three times (noise draws) on the launches that count.  Can be started again: finished launches are kept.
  python3 -B catch_run.py table DATA                            shares, differences, exact test, 95 % interval
  python3 -B catch_run.py lock PLANNER_FOLDER                   writes docs/catch_mppi_lock.json (checksums of adapter, planner and library); needed before the final runs, made only when the user has accepted the rules
dev: rehearsal and check of the power on the development launches with a slow ball in reach, only with artificial errors (0.82 and 1.11 = size of the errors of slip+mu and roll+mu against their mean), never with a filter.
final: the 500 final launches, once.  The settings are those in lean.py and pilot.py; the programs get a clean environment, so no setting can come in from outside, and every result file carries the fingerprint of the code."""
import os, sys, json, time, hashlib, subprocess; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; PY = Path.home() / ".venvs/mppi_planner/bin/python"; CODE = ("pilot.py", "lean.py", "guide.py", "library.py", "remote.py")
METHODS = dict(dev=["synthetic@0.82", "synthetic@1.11"], final=["slip+mu", "roll+mu", "imm+mu", "knet", "cv"]); PAIR = dict(dev=("synthetic@0.82", "synthetic@1.11"), final=("slip+mu", "roll+mu"))
NAME = {"slip+mu": "slip filter (ours)", "roll+mu": "rolling filter", "imm+mu": "IMM", "knet": "KalmanNet", "cv": "constant velocity", "true": "perfect knowledge", "synthetic@0.82": "artificial error 0.82", "synthetic@1.11": "artificial error 1.11"}


def mark(planner, lib):
    """Fingerprint of everything that decides the result: adapter, planner, library."""
    h = hashlib.sha256()
    for f in parts(planner, lib): h.update(f.name.encode() + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()[:16]


def parts(planner, lib): return [HERE / f for f in CODE] + sorted(p for p in Path(planner).rglob("*") if p.is_file() and p.suffix in (".py", ".xml", ".npz", ".json", ".stl", ".obj") and "__pycache__" not in p.parts and not p.name.startswith("cost_with")) + [lib]


def lock(planner):
    lib = ROOT / "outputs/catch_mppi/dev/library.npz"; planner = Path(planner).resolve(); f = ROOT / "docs" / "catch_mppi_lock.json"; assert not f.exists(), "the lock exists already"
    f.write_text(json.dumps(dict(mark=mark(planner, lib), library=str(lib.relative_to(ROOT)), made=time.strftime("%Y-%m-%d %H:%M"), files={x.name if HERE == x.parent else str(x.relative_to(planner)) if planner in x.parents else str(x.relative_to(ROOT)): hashlib.sha256(x.read_bytes()).hexdigest() for x in parts(planner, lib)}), indent=1)); print(f.read_text()[:300])


def power_ok():
    b = next(iter(Path("/sys/class/power_supply").glob("BAT*")), None); return b is None or int((b / "capacity").read_text()) >= 30 or (b / "status").read_text().strip() in ("Charging", "Full")


def work(jobs, planner, out, lib, sign, workers):
    """Runs the jobs (method, draw, launches) with a few programs at once."""
    env = dict(HOME=os.environ["HOME"], PATH="/usr/bin:/bin", NUMBA_CACHE_DIR=str(out / "numba"), LIB=str(lib), APPROACH="dbpf", MARK=sign); wait, run, t0, n = list(jobs), [], time.time(), len(jobs)
    try:
        while wait or run:
            assert power_ok(), "battery below 30 % and not charging: stopped; the same command goes on later"
            while wait and len(run) < workers:
                m, d, k, ids = wait.pop(0); f = out / f"{m}~{d}.{k:02d}.json"; run.append((f, subprocess.Popen([str(PY), "-B", str(HERE / "pilot.py"), str(planner), str(out / "launches"), m, "lean", "0", "0", str(f)], env=dict(env, DRAW=str(d), IDS=",".join(map(str, ids))), stdout=open(f.with_suffix(".log"), "a"), stderr=subprocess.STDOUT, cwd="/")))
            time.sleep(1.0); done = [x for x in run if x[1].poll() is not None]; run = [x for x in run if x[1].poll() is None]
            for f, p in done:
                assert p.returncode == 0, f"{f.name} stopped with code {p.returncode}: see {f.with_suffix('.log')}"
                print(f"{time.strftime('%H:%M:%S')} {f.stem} ready, {n - len(wait) - len(run)} of {n} parts, {(time.time() - t0) / 60:.0f} min", flush=True)
    finally: [q.terminate() for _, q in run]


def results(out, m, d=0): return {r["id"]: r for f in sorted(out.glob(f"{m}~{d}.??.json")) for r in json.loads(f.read_text())["results"]}
def caught(r): return bool(r["success"] and r["attempts"] == 1 and r["speed_grasp"] >= 0.1)                 # lifted at the first closing, out of the motion
def cut(ids, n): return [ids[i:i + n] for i in range(0, len(ids), n)]


def run(data, planner, workers):
    out = ROOT / "outputs" / "catch_mppi" / data; out.mkdir(parents=True, exist_ok=True); lib = out / "library.npz"; planner = Path(planner).resolve(); few = ROOT / "outputs/limits/planner/possible.json"
    if data == "final":                                                                                                                     # the settings are locked before the first run
        lock = ROOT / "docs" / "catch_mppi_lock.json"; assert lock.exists(), "no lock file: the settings are not frozen yet"; L = json.loads(lock.read_text()); lib.exists() or lib.write_bytes((ROOT / L["library"]).read_bytes()); assert mark(planner, lib) == L["mark"], "code, planner or library changed after the lock"
    elif not lib.exists():
        P = [subprocess.Popen([str(PY), "-B", str(HERE / "library.py"), str(planner), str(lib), "45", "0.045", "0.12", f"{k}/{workers}"], cwd="/") for k in range(workers)]; assert not any(p.wait() for p in P); subprocess.run([sys.executable, "-B", str(HERE / "library.py"), "join", str(lib), str(workers)], check=True)
    if not (out / "launches/ids.json").exists(): subprocess.run([sys.executable, "-W", "ignore", "-B", str(HERE / "export.py"), data, str(out / "launches")] + ([str(few)] if data == "dev" else []), check=True)
    ids = json.loads((out / "launches/ids.json").read_text()); sign = mark(planner, lib); print(f"{len(ids)} launches, fingerprint {sign}", flush=True)
    work([("true", 0, k, x) for k, x in enumerate(cut(ids, 17))], planner, out, lib, sign, workers); T = results(out, "true"); assert set(T) == set(ids); count = [i for i in ids if caught(T[i])]; print(f"perfect knowledge lifts a moving ball in {len(count)} of {len(ids)} launches: these count", flush=True)
    work([(m, d, k, x) for d in range(3) for m in METHODS[data] for k, x in enumerate(cut(count, 20))], planner, out, lib, sign, workers); print("ALL DONE", flush=True)


def chance(d, k, flip, rng=np.random.default_rng(0)):
    """How often (%) would a new test with k launches confirm the difference, if the launches are like these?  Both rules: exact p < 0.05 and 95 % interval above zero."""
    ok = 0
    for _ in range(1000): e = rng.choice(d, k); ok += flip(e, 3, 1) < 0.05 and np.percentile(rng.multinomial(k, np.full(k, 1 / k), 1000) @ e / k, 2.5) > 0
    return ok / 10


def table(data):
    from remote import locked
    locked(); import step_14b_catch_table as TB
    out = ROOT / "outputs" / "catch_mppi" / data; T = results(out, "true"); ids = sorted(i for i in T if caught(T[i])); R = {}; marks = {json.loads(f.read_text())["mark"] for f in out.glob("*~?.??.json")}; assert len(marks) == 1, "results of different code"
    for m in METHODS[data]:
        S = [results(out, m, d) for d in range(3)]
        if all(set(ids) <= set(s) for s in S): R[m] = S
        else: print(f"{m}: not complete")
    v = np.array([T[i]["speed_grasp"] for i in ids]); print(f"{len(T)} launches; {sum(r['success'] for r in T.values())} balls lifted with perfect knowledge, {len(ids)} of them while still rolling (ball speed {np.percentile(v, 5):.2f} / {np.median(v):.2f} / {np.percentile(v, 95):.2f} m/s = 5 / 50 / 95 %): these launches count")
    mean = lambda S, g: np.mean([[float(g(s[i])) for i in ids] for s in S], 0); med = lambda S, k: np.array([s[i][k] for s in S for i in ids if s[i][k] is not None], float)
    print(f"{'method':24s}{'lifted in motion':>17s}{'draws':>16s}{'lifted at all':>15s}{'never closed':>14s}{'time to the grasp':>19s}{'hand - ball at the first closing':>34s}{'ball hidden before it':>23s}{'errors':>8s}")
    for m, S in [("true", [T])] + list(R.items()):
        o = np.array([s[i]["offsets_mm"][0] for s in S for i in ids if s[i]["offsets_mm"]]); g = [100 * np.mean([caught(s[i]) for i in ids]) for s in S]
        print(f"{NAME[m]:24s}{np.mean(g):15.1f} %{' / '.join(f'{x:.0f}' for x in g):>16s}{100 * mean(S, lambda r: r['success']).mean():13.1f} %{100 * mean(S, lambda r: r['attempts'] == 0).mean():12.1f} %{mean(S, lambda r: r['t_grasp'] if r['success'] else 9.0).mean():17.2f} s{np.median(o):12.1f} mm (90 % {np.percentile(o, 90):5.1f}){np.median(med(S, 'blind')):19.2f} s{sum(bool(s[i]['error']) for s in S for i in ids):8d}")
    touch = {k: sum(s[i]["contacts"][k] > 0 for S in [[T]] + list(R.values()) for s in S for i in ids) for k in ("self", "ground")}; print(f"runs in which the arm touches itself: {touch['self']}, the floor: {touch['ground']}")
    a, b = PAIR[data]
    if a in R and b in R:
        for n, g, s in (("lifted in motion (points) - THE TEST", caught, 100), ("lifted at all (points)", lambda r: r["success"], 100), ("time to the grasp (s, never = 9)", lambda r: r["t_grasp"] if r["success"] else 9.0, 1)):
            d = mean(R[a], g) - mean(R[b], g); x = s * np.array(TB.boot(d)); print(f"{NAME[a]} against {NAME[b]}, {n}: {x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]" + (f", better in {int((d > 1e-9).sum())}, worse in {int((d < -1e-9).sum())} launches, exact one-sided p = {TB.flip(d, 3, 1):.4g}" if s == 100 else f", faster in {int((d < -1e-9).sum())}, slower in {int((d > 1e-9).sum())} launches"))
    if data == "dev" and a in R and b in R:
        used = set(json.loads((ROOT / "outputs/limits/planner/possible.json").read_text())[:53]); d = mean(R[a], caught) - mean(R[b], caught)
        for n, w in (("launches on which the settings were chosen", np.array([i in used for i in ids])), ("launches never used before", np.array([i not in used for i in ids]))): print(f"   {n}: {w.sum()} count, {100 * mean(R[a], caught)[w].mean():.0f} % against {100 * mean(R[b], caught)[w].mean():.0f} %")
        print("chance that the test on new launches confirms the lead: " + ", ".join(f"{k} launches {chance(d, k, TB.flip):.0f} %" for k in sorted({len(ids) // 2, len(ids), 2 * len(ids), 4 * len(ids)})))


if __name__ == "__main__": run(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 3) if sys.argv[1] == "run" else dict(table=table, lock=lock)[sys.argv[1]](sys.argv[2])
