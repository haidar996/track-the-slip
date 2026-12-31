"""Both catching tests again with corrected filters.  Rules: docs/corrected_catching_design.md (written before the first run).  An analysis of known launches, no test.  Locked files and stored results are only read.
Run from ball_estimation/:  python3 -W ignore -B experiments/corrected_catching_2026-12-31/catching.py PART
  try               one part of the REHEARSAL set of the second test (20 launches, not part of the test): times, and check A1.  No comparison of filters
  run [WORKERS]     all 4500 runs; can be started again, finished launches are kept
  check             check A1: a run without a different answer must be identical to the stored one.  Shows no share
  table             after the check: the unchanged statistics of both tests -> outputs/corrected_catching/result.json, single_runs.csv"""
import os, sys, json, time, hashlib, subprocess; sys.dont_write_bytecode = True; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; OLD = ROOT / "experiments/planner_2026-12-25"; sys.path[:0] = [str(OLD), str(ROOT / "experiments/catch_2")]; import catch_run as R
OUT, PLANNER, LIB, MARK = ROOT / "outputs/corrected_catching", ROOT / "outputs/catch_mppi_2/planner", ROOT / "outputs/catch_mppi/dev/library.npz", "bcba4b2d5e73e407"
FIRST, SECOND, METHODS, SETS, CHUNK, ROOM = ROOT / "outputs/catch_mppi/final", ROOT / "outputs/catch_mppi_2", ("slip+mu", "roll+mu", "imm+mu"), range(1, 8), 5, 1300; read = lambda p: json.loads(Path(p).read_text())
PLACES = {"first": (FIRST, FIRST / "launches", OUT / "first/outputs/catch_mppi/final")} | {s: (SECOND / f"set{s}/runs", SECOND / f"set{s}/launches", OUT / f"second/set{s}/runs") for s in SETS}          # stored runs, recordings, new runs


def jobs(places):
    """The parts of the stored runs, with the same launches in the same order."""
    return [(f.stem, [r["id"] for r in read(f)["results"]], rec, new) for old, rec, new in places.values() for m in METHODS for f in sorted(old.glob(f"{m}~?.??.json"))]


def free_mb(): return int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) // 1024


def work(todo, workers):
    """catch_run.work with two more variables for the planner's process: the other helper, and the file for the differences.
    The planner's process keeps about 90 MB per launch, so every part of 20 launches is done by processes with at most CHUNK launches (the program goes on where the last one stopped), and a new one waits until ROOM MB are free."""
    assert R.mark(PLANNER, LIB) == MARK == read(ROOT / "docs/catch_mppi_lock.json")["mark"], "not the locked planner and adapter"; rules = hashlib.sha256((ROOT / "docs/corrected_catching_design.md").read_bytes()).hexdigest()[:16]
    env = dict(HOME=os.environ["HOME"], PATH="/usr/bin:/bin", NUMBA_CACHE_DIR=str(OUT / "numba"), LIB=str(LIB), APPROACH="dbpf", MARK=MARK, PROJECT_PYTHON=str(HERE / "helper.sh"))
    def left(j): f = j[3] / f"{j[0]}.json"; there = {r["id"] for r in read(f)["results"]} if f.exists() else set(); return [i for i in j[1] if i not in there]
    wait = [j for j in todo if left(j)]; run, t0, n, ready = [], time.time(), len(wait), 0; print(f"{time.strftime('%F %T')}: {n} of {len(todo)} parts to do, {sum(len(left(j)) for j in wait)} runs, {workers} at the same time; rules {rules}", flush=True)
    try:
        while wait or run:
            assert R.power_ok(), "battery below 30 % and not charging: stopped; the same command goes on later"
            while wait and len(run) < workers and free_mb() > ROOM:
                name, ids, rec, new = j = wait.pop(0); m, d = name.split(".")[0].split("~"); new.mkdir(parents=True, exist_ok=True); f = new / f"{name}.json"; now = left(j)[:CHUNK]
                run.append((j, f, now, subprocess.Popen(["nice", "-n", "5", str(R.PY), "-B", str(OLD / "pilot.py"), str(PLANNER), str(rec), m, "lean", "0", "0", str(f)], env=dict(env, DRAW=d, IDS=",".join(map(str, now)), DIFF_LOG=str(f.with_suffix(".diff"))), stdout=open(f.with_suffix(".log"), "a"), stderr=subprocess.STDOUT, cwd="/")))
            time.sleep(0.5); done = [x for x in run if x[3].poll() is not None]; run = [x for x in run if x[3].poll() is None]
            for j, f, now, p in done:
                rest = left(j); assert p.returncode == 0 and not set(now) & set(rest), f"{f.name} stopped with code {p.returncode}: see {f.with_suffix('.log')}"
                if rest: wait.insert(0, j); continue
                ready += 1; print(f"{time.strftime('%H:%M:%S')} {f.parent.parent.name if f.parent.name == 'runs' else 'first'} {f.stem} ready, {ready} of {n} parts, {(time.time() - t0) / 60:.0f} min, {free_mb()} MB free", flush=True)
    finally: [x[3].terminate() for x in run]


def runs(place):
    """{(method, draw, launch): (stored run, new run, differences)} of one place."""
    old, _, new = place; out = {}
    for f in sorted(old.glob("*~?.??.json")):
        m, d = f.stem.split(".")[0].split("~")
        if m not in METHODS or not (new / f.name).exists(): continue
        diff = {q["launch"]: q for q in map(json.loads, (new / f.name).with_suffix(".diff").read_text().splitlines())}; b = {r["id"]: r for r in read(new / f.name)["results"]}; assert read(new / f.name)["mark"] == MARK          # after an interruption a launch can stand there twice: the last line belongs to the finished run
        for r in read(f)["results"]: out[m, int(d), r["id"]] = (r, b.get(r["id"]), diff.get(r["id"]))
    return out


def same(a, b): return {k: v for k, v in a.items() if k not in ("ms", "seconds")} == {k: v for k, v in b.items() if k not in ("ms", "seconds")}


def check(places, complete=True):
    A = {(p, *k): v for p, place in places.items() for k, v in runs(place).items()}; gap = [k for k, (a, b, d) in A.items() if b is None or d is None]; print(f"{len(A)} runs, {len(gap)} missing"); assert not (complete and gap), gap[:5]; A = {k: v for k, v in A.items() if k not in set(gap)}
    quiet = {k for k, (_, _, d) in A.items() if not d["different"]}; bad = [k for k in quiet if not same(*A[k][:2])]; print(f"no answer differs in {len(quiet)} runs, identical to the stored run: {len(quiet) - len(bad)}, NOT identical: {len(bad)} {bad[:5]}")
    for m in METHODS: q = [d for k, (_, _, d) in A.items() if k[1] == m]; print(f"   {m:8s} some answer differs in {sum(d['different'] > 0 for d in q)} of {len(q)} runs, by more than 1 mm in {sum(d['largest_mm'] > 1 for d in q)}, by more than 10 mm in {sum(d['largest_mm'] > 10 for d in q)}; questions per run {np.median([d['asked'] for d in q]):.0f}")
    new = [k for k, (a, b, _) in A.items() if b["error"] and not a["error"]]; print(f"runs with an error: stored {sum(bool(a['error']) for a, _, _ in A.values())}, new {sum(bool(b['error']) for _, b, _ in A.values())}, only new: {new}"); print("CHECK A1 PASSED" if not bad else "CHECK A1 FAILED: find the reason before any evaluation", flush=True); return A, not bad


def table():
    A, ok = check(PLACES); assert ok and len(A) == 4500, (ok, len(A)); K = {"first": sorted({k[3] for k in A if k[0] == "first"}), "second": sorted({(k[0], k[3]) for k in A if k[0] != "first"})}; assert [len(v) for v in K.values()] == [49, 451]; print("\nEverything from here on is an ANALYSIS of known launches; the words TEST and CONFIRMED below come from the unchanged programs of the tests.\n")
    link = lambda new, old: new.exists() or (new.parent.mkdir(parents=True, exist_ok=True), new.symlink_to(old))
    for s in SETS: [link(OUT / f"second/set{s}" / q, SECOND / f"set{s}" / q) for q in ("count.json", "perfect")]
    for f in FIRST.glob("*~?.??.json"): f.name.startswith(("true", "knet", "cv")) and link(PLACES["first"][2] / f.name, f)
    from remote import locked
    locked(); import big, step_14b_catch_table as TB; res = OUT / "second/result.json"; res.exists() and res.unlink(); big.OUT = OUT / "second"; print("########## second test, corrected filters, unchanged program big.table"); big.table(list(SETS)); root, R.ROOT = R.ROOT, OUT / "first"; print("\n########## first test, corrected filters, unchanged program catch_run.table"); R.table("final"); R.ROOT = root
    G = dict(motion=lambda r: float(R.caught(r)), lifted=lambda r: float(bool(r["success"])), time=lambda r: float(r["t_grasp"] if r["success"] else 9.0)); J = {}
    for t, keys in K.items():
        at = lambda k: (k if t == "second" else ("first", k)); val = lambda m, g, w: np.mean([[G[g](A[(at(k)[0], m, d, at(k)[1])][w]) for k in keys] for d in range(3)], 0); J[t] = o = dict(launches=len(keys), means={}, comparisons={}, changed={})
        for w, name in ((0, "tested"), (1, "corrected")):
            o["means"][name] = {m: {g: float(val(m, g, w).mean()) for g in G} for m in METHODS}
            for a, b, g in (("slip+mu", "roll+mu", "motion"), ("slip+mu", "roll+mu", "lifted"), ("slip+mu", "roll+mu", "time"), ("slip+mu", "imm+mu", "motion")):
                d = val(a, g, w) - val(b, g, w); q = (1 if g == "time" else 100) * np.array(TB.boot(d)); o["comparisons"].setdefault(f"{a} - {b}, {g}", {})[name] = dict(difference=float(q[0]), low=float(q[1]), high=float(q[2]), better=int(((d > 1e-9) if g != "time" else (d < -1e-9)).sum()), worse=int(((d < -1e-9) if g != "time" else (d > 1e-9)).sum())) | ({} if g == "time" else dict(p=TB.flip(d, 3, 1)))
        for m in METHODS: q = [v for k, v in A.items() if k[1] == m and (k[0] == "first") == (t == "first")]; o["changed"][m] = dict(runs=len(q), some_answer=sum(d["different"] > 0 for _, _, d in q), over_1_mm=sum(d["largest_mm"] > 1 for _, _, d in q), over_10_mm=sum(d["largest_mm"] > 10 for _, _, d in q), other_run=sum(not same(a, b) for a, b, _ in q), now_caught=sum(R.caught(b) and not R.caught(a) for a, b, _ in q), no_longer=sum(R.caught(a) and not R.caught(b) for a, b, _ in q))
    stored = read(SECOND / "result.json"); mine = J["second"]["comparisons"]["slip+mu - roll+mu, motion"]["tested"]; assert abs(mine["difference"] - stored["primary"]["difference"]) < 1e-9 and abs(mine["p"] / stored["primary"]["p"] - 1) < 1e-9 and all(abs(J["second"]["means"]["tested"][m][g] - stored["means"][m][g]) < 1e-12 for m in METHODS for g in G), "the tested numbers do not come out"; new = read(res); mine = J["second"]["comparisons"]["slip+mu - roll+mu, motion"]["corrected"]; assert abs(mine["difference"] - new["primary"]["difference"]) < 1e-9; J["second"]["program_of_the_test"] = new
    print("\n########## tested -> corrected")
    for t, o in J.items():
        print(f"{t} test, {o['launches']} launches: lifted while rolling " + ", ".join(f"{m} {100 * o['means']['tested'][m]['motion']:.1f} -> {100 * o['means']['corrected'][m]['motion']:.1f} %" for m in METHODS)); [print(f"   {n}: " + " -> ".join(f"{q['difference']:+.2f} [{q['low']:+.2f}, {q['high']:+.2f}]" + (f" p = {q['p']:.2g}" if "p" in q else "") + f" ({q['better']} / {q['worse']})" for q in c.values())) for n, c in o["comparisons"].items()]; [print(f"   {m}: {c}") for m, c in o["changed"].items()]
    (OUT / "result.json").write_text(json.dumps(J, indent=1)); row = lambda k, a, b, d: ",".join(map(str, (k[1], k[0], k[3], k[2], *(x for r in (a, b) for x in (int(r["success"]), r["attempts"], "" if r["t_grasp"] is None else round(r["t_grasp"], 3), int(R.caught(r)))), d["asked"], d["different"], round(d["largest_mm"], 3))))
    (OUT / "single_runs.csv").write_text("method,set,launch,draw,tested_lifted,tested_closings,tested_t_grasp,tested_caught_rolling,corrected_lifted,corrected_closings,corrected_t_grasp,corrected_caught_rolling,questions,different_answers,largest_difference_mm\n" + "\n".join(row(k, *v) for k, v in sorted(A.items(), key=lambda x: tuple(map(str, x[0])))) + "\n"); print("written: result.json, single_runs.csv")


if __name__ == "__main__":
    c = ARG[0]
    if c == "try": T = {0: (SECOND / "set0/runs", SECOND / "set0/launches", OUT / "rehearsal/set0/runs")}; t = time.time(); work([j for j in jobs(T) if j[0] == (ARG[1] if len(ARG) > 1 else "slip+mu~0.00")], 1); check(T, complete=False); print(f"{time.time() - t:.0f} s")
    elif c == "run": work(jobs(PLACES), int(ARG[1]) if len(ARG) > 1 else 2); print("ALL DONE", flush=True)
    elif c == "check": check(PLACES)
    elif c == "table": table()
