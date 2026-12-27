"""LARGER catch test: new launches of simulator C, the unchanged planner, adapter and filters of the first catch test.   Rules: docs/catch_test_2_design.md
  big.py truth SET                 true motion of 500 new launches (SET 1 to 7; 0 = rehearsal), with computed pictures (no rendering)
  big.py select SET PLANNER        planner with perfect knowledge on all of them: which launches count
  big.py record SET                the launches that count are recorded with the camera of all tests
  big.py filters SET PLANNER       every filter, three noise draws, on the launches that count
  big.py all PLANNER               the four steps for sets 1 to 7 (needs the lock); can be started again, finished parts are kept
  big.py lock PLANNER | verify     checksums -> docs/catch_test_2_files.json
  big.py table [0]                 ONCE, when everything is finished (0 = rehearsal: only technical numbers, no comparison of filters)
At most 2 programs at once; stops when the battery is below 30 % and not charging."""
import os, sys, json, time, hashlib; sys.dont_write_bytecode = True; A = sys.argv[1:]; sys.argv = sys.argv[:1]
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; OLD = ROOT / "experiments/planner_2026-12-25"; sys.path.insert(0, str(OLD)); import catch_run as R
OUT, LOCK, LIB = ROOT / "outputs/catch_mppi_2", ROOT / "docs/catch_test_2_files.json", ROOT / "outputs/catch_mppi/dev/library.npz"; BASE, SETS, WORKERS, METHODS, PAIR = 20270300, range(1, 8), 2, ["slip+mu", "roll+mu", "imm+mu"], ("slip+mu", "roll+mu")
seed = lambda s, i, d: 5_000_000_000 + 1_000_000 * s + 20_000 * d + i                                       # camera noise; never used before
ids = lambda f: json.loads(f.read_text())


# ---------------------------------------------------------------- launches
def truth(s):
    """The launches of set s come from the rule of the final test (step_15a, function fresh, simulator C) with a new base number."""
    from multiprocessing import Pool; from step_15a_make_final import fresh; from step_9b_make_truth import job
    o = OUT / f"set{s}/truth"; o.mkdir(parents=True, exist_ok=True); X = fresh("C", BASE + s); todo = [(i, X[i], o) for i in range(500) if not (o / f"launch_{i:04d}.npz").exists()]
    with Pool(WORKERS) as p: [None for _ in p.imap_unordered(job, todo)]
    export(s, range(500), "computed", 1)


def computed(s, i):
    """Recording without rendering: the function that made the pictures of simulator D and that replaces pictures hidden by the resting arm."""
    from step_9f_make_d_records import detect, shift
    r = np.load(OUT / f"set{s}/truth/launch_{i:04d}.npz"); c = np.load(ROOT / "outputs/raw_60hz_c_dev/launch_0000.npz"); t, P, ft = r["t_phys"], r["pos3"], c["frame_t"]; at = np.stack([np.interp(ft, t, P[:, j]) for j in range(3)], 1); V = np.stack([np.interp(ft, t, r["vel3"][:, j]) for j in (0, 1)], 1)
    return dict(t_phys=t, pos=P[:, :2], vel=r["vel3"][:, :2], pos_z=P[:, 2], spin=r["spin"], bounces=r["bounces"], frame_t=ft, uvz=np.array([detect(p) for p in at]) + np.c_[shift(at[:, :2], 10_000 * s + i), np.zeros(len(at))], true_xy=at[:, :2], true_v=V, p0=r["p0"], v0=r["v0"], mu=np.nan, e=np.nan, **{k: c[k] for k in ("fps", "T", "cam_height", "cam_fovy", "cam_w", "cam_rows")}, **{k: r[k] for k in r.files if k.startswith("phys_")})


def recorded(s, i):
    """Recording of the camera; pictures in which the resting arm hid the ball get the computed detection (as step_14a_catch.launch)."""
    from step_9f_make_d_records import detect, shift
    f = np.load(OUT / f"set{s}/raw/launch_{i:04d}.npz"); raw = {k: f[k] for k in f.files}; hid = np.flatnonzero(np.isnan(raw["uvz"][:, 0])); at = np.c_[raw["true_xy"], np.interp(raw["frame_t"], raw["t_phys"], raw["pos_z"])]
    if len(hid): raw["uvz"] = raw["uvz"].copy(); raw["uvz"][hid] = np.array([detect(p) for p in at[hid]]) + np.c_[shift(at[:, :2], 10_000 * s + i)[hid], np.zeros(len(hid))]
    return raw


def export(s, which, kind, draws):
    """The same files for the planner as planner_2026-12-25/export.py."""
    from remote import locked
    L = locked().L; out = OUT / f"set{s}" / ("launches" if kind == "recorded" else "all"); out.mkdir(parents=True, exist_ok=True)
    for i in which:
        f = out / f"launch_{i:04d}.npz"
        if f.exists(): continue
        raw = (recorded if kind == "recorded" else computed)(s, i); t = np.load(OUT / f"set{s}/truth/launch_{i:04d}.npz"); C = [L.apply_condition(L.CAM, raw, L.CONDITIONS["all_real"], seed(s, i, d)) for d in range(draws)]; g = out / f"part_{i:04d}.npz"
        np.savez(g, t=raw["t_phys"], pos=t["pos3"], vel=t["vel3"], spin=raw["spin"], a0=raw["phys_a0"], k=raw["phys_k"], mu_s=raw["phys_mu_s"], **{f"{q}_{d}": c[q] for d, c in enumerate(C) for q in ("t_capture", "t_arrival", "xy", "valid")}); g.rename(f)


# ---------------------------------------------------------------- runs of the planner
def pilot(s, planner, jobs, folder, sub):
    """catch_run.work, unchanged; it reads its launches from OUT/launches, so every kind of run has its own folder with a link."""
    o = OUT / f"set{s}/{sub}"; o.mkdir(parents=True, exist_ok=True); l = o / "launches"; l.is_symlink() or l.symlink_to((OUT / f"set{s}/{folder}").resolve()); os.environ.pop("DRAW", None); R.work(jobs, planner, o, LIB, R.mark(planner, LIB), WORKERS); return o


def select(s, planner):
    o = pilot(s, planner, [("true", 0, k, x) for k, x in enumerate(R.cut(list(range(500)), 25))], "all", "perfect"); T = R.results(o, "true"); assert set(T) == set(range(500)); c = [i for i in range(500) if R.caught(T[i])]; (OUT / f"set{s}/count.json").write_text(json.dumps(c)); print(f"set {s}: {len(c)} of 500 launches count", flush=True)


def record(s):
    from multiprocessing import Pool; import step_9c_render_truth as V
    o = OUT / f"set{s}/raw"; o.mkdir(exist_ok=True); c = ids(OUT / f"set{s}/count.json"); todo = [(OUT / f"set{s}/truth/launch_{i:04d}.npz", o) for i in c if not (o / f"launch_{i:04d}.npz").exists()]; t = time.time()
    with Pool(WORKERS, initializer=V._init, initargs=("arena",)) as p: [None for _ in p.imap_unordered(V._job, todo)]
    export(s, c, "recorded", 3); print(f"set {s}: {len(c)} launches recorded, {(time.time() - t) / 60:.1f} min", flush=True)


def filters(s, planner, methods=METHODS): pilot(s, planner, [(m, d, k, x) for d in range(3) for m in methods for k, x in enumerate(R.cut(ids(OUT / f"set{s}/count.json"), 20))], "launches", "runs")


# ---------------------------------------------------------------- lock
def files():
    F = [HERE / "big.py", ROOT / "docs/catch_test_2_design.md", ROOT / "outputs/d_shift_fit.json", ROOT / "outputs/raw_60hz_c_dev/launch_0000.npz", OLD / "catch_run.py", *(ROOT / "experiments" / f for f in ("step_9b_make_truth.py", "step_9c_render_truth.py", "step_9f_make_d_records.py", "step_14a_catch.py", "step_14b_catch_table.py", "step_15a_make_final.py"))]; return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in F}


def lock(planner): assert not LOCK.exists() and not any((OUT / f"set{s}").exists() for s in SETS), "locked already, or new launches exist"; LOCK.write_text(json.dumps(dict(made=time.strftime("%F %T"), planner_and_adapter=R.mark(planner, LIB), files=files()), indent=1)); print("locked:", len(files()), "files, planner and adapter", R.mark(planner, LIB))


def verify(planner=None):
    from step_15c_freeze import verify as frozen
    L = ids(LOCK); now = files(); bad = [k for k, v in L["files"].items() if now.get(k) != v] + list(frozen(True)); assert L["planner_and_adapter"] == ids(ROOT / "docs/catch_mppi_lock.json")["mark"], "not the planner of the first test"
    if planner: assert R.mark(planner, LIB) == L["planner_and_adapter"], "planner or adapter changed"
    assert not bad, f"changed after the lock: {bad}"; print("nothing changed after the lock", flush=True)


def everything(planner):
    verify(planner)
    for s in SETS:
        d = OUT / f"set{s}"
        if not (d / "all" / "launch_0499.npz").exists(): truth(s)
        if not (d / "count.json").exists(): select(s, planner)
        record(s); filters(s, planner); print(f"{time.strftime('%H:%M:%S')} SET {s} READY", flush=True)
    print("ALL SETS READY", flush=True)


# ---------------------------------------------------------------- table
def table(sets):
    from remote import locked
    locked(); import step_14b_catch_table as TB
    test = 0 not in sets
    if test: verify(); assert not (OUT / "result.json").exists(), "evaluated already, and this is done only once"
    K, X = [], {m: [{}, {}, {}] for m in METHODS}; T = {}; marks = set()
    for s in sets:
        c = ids(OUT / f"set{s}/count.json"); K += [(s, i) for i in c]; o = OUT / f"set{s}"; T |= {(s, i): r for i, r in R.results(o / "perfect", "true").items()}; marks |= {ids(f)["mark"] for q in ("perfect", "runs") for f in (o / q).glob("*~?.??.json")}
        for m in METHODS:
            for d in range(3): X[m][d] |= {(s, i): r for i, r in R.results(o / "runs", m, d).items()}
    assert len(marks) == 1 and all(set(K) == set(x) for S in X.values() for x in S), "runs are missing or of different code"
    v = np.array([T[k]["speed_grasp"] for k in K]); print(f"{500 * len(sets)} launches, {len(K)} count (ball speed at the grasp {np.percentile(v, 5):.2f} / {np.median(v):.2f} / {np.percentile(v, 95):.2f} m/s); runs with an error: {sum(bool(x[k]['error']) for S in X.values() for x in S for k in K)}")
    if not test: print("rehearsal: contacts", {q: sum(x[k]["contacts"][q] > 0 for S in X.values() for x in S for k in K) for q in ("self", "ground")}, "- no comparison of filters is shown"); return
    G = dict(motion=(R.caught, 100), lifted=(lambda r: bool(r["success"]), 100), time=(lambda r: r["t_grasp"] if r["success"] else 9.0, 1)); M = {m: {g: np.mean([[float(f(x[k])) for k in K] for x in S], 0) for g, (f, _) in G.items()} for m, S in X.items()}
    for m, S in X.items(): print(f"{R.NAME[m]:20s} lifted while rolling {100 * M[m]['motion'].mean():5.1f} % (draws {' / '.join(f'{100 * np.mean([R.caught(x[k]) for k in K]):.1f}' for x in S)}), lifted at all {100 * M[m]['lifted'].mean():5.1f} %, never closed {100 * np.mean([x[k]['attempts'] == 0 for x in S for k in K]):4.1f} %, time {M[m]['time'].mean():.2f} s, touches itself {sum(x[k]['contacts']['self'] > 0 for x in S for k in K)}, the floor {sum(x[k]['contacts']['ground'] > 0 for x in S for k in K)}")
    def compare(a, b, g):
        d = M[a][g] - M[b][g]; q = G[g][1] * np.array(TB.boot(d)); w = d if g != "time" else -d
        if g == "time": rng = np.random.default_rng(0); n = sum(int((rng.choice((-1.0, 1.0), (10000, len(w))) @ w >= w.sum() - 1e-9).sum()) for _ in range(20)); p = (n + 1) / 200001
        else: p = TB.flip(d, 3, 1)
        ok = p < .05 and (q[1] > 0 if g != "time" else q[2] < 0); return dict(a=a, b=b, measure=g, difference=float(q[0]), low=float(q[1]), high=float(q[2]), p=float(p), better=int((w > 1e-9).sum()), worse=int((w < -1e-9).sum()), interval_ok=bool(ok))
    P = compare(*PAIR, "motion"); Q = [compare(*PAIR, "lifted"), compare(*PAIR, "time"), compare("slip+mu", "imm+mu", "motion")]; o = np.argsort([x["p"] for x in Q]); h = 0.0
    for n, j in enumerate(o): h = max(h, min(1.0, (3 - n) * Q[j]["p"])); Q[j].update(holm=h, confirmed=bool(h < .05 and Q[j]["interval_ok"]))
    P["confirmed"] = P["interval_ok"]; say = lambda x: f"{R.NAME[x['a']]} against {R.NAME[x['b']]}, {x['measure']}: {x['difference']:+.2f} [{x['low']:+.2f}, {x['high']:+.2f}], better in {x['better']}, worse in {x['worse']} launches, p = {x['p']:.2g}"
    print("\nPRIMARY TEST:", "CONFIRMED" if P["confirmed"] else "NOT CONFIRMED", "\n  ", say(P)); print("SECONDARY (Holm over 3):"); [print("  ", "confirmed" if x["confirmed"] else "NOT confirmed", f"(corrected p = {x['holm']:.2g})", say(x)) for x in Q]
    (OUT / "result.json").write_text(json.dumps(dict(evaluated=time.strftime("%F %T"), launches=500 * len(sets), count=len(K), means={m: {g: float(x.mean()) for g, x in M[m].items()} for m in M}, primary=P, secondary=Q), indent=1))


if __name__ == "__main__":
    from remote import locked; locked(); c, *a = A; pl = lambda x: Path(x).resolve()
    if c in ("truth", "record"): s = int(a[0]); s in SETS and verify(); dict(truth=truth, record=record)[c](s)
    elif c in ("select", "filters"): s = int(a[0]); s in SETS and verify(pl(a[1])); (select(s, pl(a[1])) if c == "select" else filters(s, pl(a[1])))
    elif c == "all": everything(pl(a[0]))
    elif c == "lock": lock(pl(a[0]))
    elif c == "verify": verify()
    elif c == "table": table([0] if a == ["0"] else list(SETS))
