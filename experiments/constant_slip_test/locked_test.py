#!/usr/bin/env python3
"""Locked test in simulation: is the memory of the spin better than a learned constant slip after a bounce?   Rules: docs/constant_slip_test_design.md

  locked_test.py check           development launches (known): the program must repeat the stored errors of every filter
  locked_test.py lock | verify   checksums -> docs/constant_slip_test_files.json, before the random number of the launches is published
  locked_test.py run NAME        random number -> 500 launches -> recordings.  Can be started again, finished launches are kept
  locked_test.py errors NAME     errors of all filters, written once; prints no result
  locked_test.py table NAME      the tests, ONCE
NAME = test, or dry = rehearsal with 6 launches of another random number (prints only technical numbers), or dev = development launches (errors, table).

The launches come from the unchanged programs of the final test (step_15a_make_final.fresh, step_9b_make_truth, step_9c_render_truth), the filters and their numbers from the analysis of
2026-12-27 (experiments/review_2026-12-27/constant_slip) and of 2026-12-25 (experiments/review_2026-12-25/spinmem), the decision rule from step_15b_final_test.  Nothing is learned here."""
import hashlib, importlib.util, json, os, sys, time
sys.dont_write_bytecode = True; ARGV, sys.argv = sys.argv[1:], sys.argv[:1]
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
OUT, RULES, LOCK = ROOT / "outputs/constant_slip_test", ROOT / "docs/constant_slip_test_design.md", ROOT / "docs/constant_slip_test_files.json"
CONST, MEMORY = ROOT / "experiments/review_2026-12-27/constant_slip", ROOT / "experiments/review_2026-12-25/spinmem"
ROUND = dict(test=6768756, dry=1_000_000)                                       # rounds of the public random numbers of drand (League of Entropy, default chain): one every 30 s
GENESIS, PERIOD, SOURCES = 1595431050, 30, ("https://api.drand.sh", "https://drand.cloudflare.com")
N, WORKERS, NOISE = dict(test=500, dry=6), 3, dict(test=6_000_000_000, dry=5_900_000_000)      # launches; programs at the same time; camera noise of launch i = this number + i (never used before)
CONDS = ["all_real", "ideal", "noise", "all_plane", "dropout_silent_noisy"]
ROLL = dict(ideal="roll+mu+E", noise="roll+mu", all_real="roll+mu", all_plane="roll+mu", dropout_silent_noisy="roll")      # best rolling filter on the validation launches of B, as in the final test
WORST = 1000.0                                                            # mm, error of a forecast that is not a number (rule of the final test)
read = lambda p: json.loads(Path(p).read_text()); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
published = lambda name: GENESIS + (ROUND[name] - 1) * PERIOD


# ---------------------------------------------------------------- lock
def files():
    """Everything that this test adds to the 1021 files of the final test, which are checked as well (step_15c_freeze.verify)."""
    F = [Path(__file__).resolve(), RULES, *(CONST / f for f in ("slipkf.py", "slipkf_core.cpp")), *(MEMORY / f for f in ("slipkf.py", "slipkf_core.cpp")), *sorted((CONST / "outputs/build").glob("*.so")), *sorted((MEMORY / "outputs/build").glob("*.so")),
         *sorted((ROOT / "outputs/review_constant_slip").glob("constant_sim*_s?.json")), *sorted((ROOT / "outputs/review_constant_slip").glob("assumed_sim_s?.json")), *sorted((MEMORY / "numbers").glob("f*_s?.json")), ROOT / "docs/protocol_v2_files.txt", ROOT / "docs/protocol_v2_versions.json"]
    return {str(f.relative_to(ROOT)): sha(f) for f in F}


def lock():
    assert "STATUS: LOCKED" in RULES.read_text().splitlines() and str(ROUND["test"]) in RULES.read_text(), "the rules are not finished"; assert not LOCK.exists() and not (OUT / "test").exists(), "locked already"
    left = published("test") - time.time(); assert left > 0, "the random number of this round is already public"; LOCK.write_text(json.dumps(dict(made=time.strftime("%F %T %z"), round=ROUND["test"], files=files()), indent=1)); verify(); print(f"locked: {len(files())} files; round {ROUND['test']} is published in {left / 60:.0f} min")


def verify():
    from step_15c_freeze import verify as frozen
    L, now = read(LOCK), files(); bad = [k for k in L["files"] | now if L["files"].get(k) != now.get(k)] + list(frozen(True)); assert L["round"] == ROUND["test"] and not bad, f"changed after the lock: {bad}"; print("nothing changed after the lock", flush=True)


# ---------------------------------------------------------------- launches
def beacon(name):
    """The number that decides the launches.  It is published after the rules, so nobody could know the launches before."""
    f = OUT / name / "beacon.json"
    if f.exists(): return read(f)
    from urllib.request import Request, urlopen
    left = published(name) - time.time(); assert left < 0, f"round {ROUND[name]} is published in {left / 60:.1f} min"; B = [json.loads(urlopen(Request(f"{u}/public/{ROUND[name]}", headers={"User-Agent": "curl/7.81"}), timeout=30).read()) for u in SOURCES]
    s = B[0]["signature"]; r = hashlib.sha256(bytes.fromhex(s)).hexdigest(); assert all(b["round"] == ROUND[name] and b["signature"] == s for b in B) and r == B[0]["randomness"], "the two sources do not agree"
    q = dict(round=ROUND[name], published=time.strftime("%F %T UTC", time.gmtime(published(name))), randomness=r, signature=s, base=int(r[:8], 16), read=time.strftime("%F %T UTC", time.gmtime())); f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(q, indent=1)); return q


def power():
    b = next(iter(Path("/sys/class/power_supply").glob("BAT*")), None); return b is None or int((b / "capacity").read_text()) >= 30 or (b / "status").read_text().strip() in ("Charging", "Full")


def _guarded(a):
    f, x = a
    if not power(): return False
    f(x); return True


def pool(f, jobs, what, **kw):
    print(f"{what}: {len(jobs)} launches to do ({WORKERS} workers)", flush=True); t0, off = time.time(), 0
    if not jobs: return
    with Pool(WORKERS, **kw) as p:
        for n, ok in enumerate(p.imap_unordered(_guarded, [(f, j) for j in jobs]), 1):
            off += not ok
            if n % 50 == 0 or n == len(jobs): t = time.time() - t0; print(f"  {n}/{len(jobs)}, {t / 60:.1f} min, about {t / n * (len(jobs) - n) / 60:.0f} min left", flush=True)
    if off: sys.exit(f"stopped: battery below 30 % and not charging, {off} launches left; start the same command again")


def run(name):
    if name == "test": verify()
    os.nice(10); b = beacon(name); print(f"round {b['round']}, published {b['published']}: base number {b['base']}", flush=True); T, R = OUT / name / "truth", OUT / name / "raw"; T.mkdir(exist_ok=True); R.mkdir(exist_ok=True); I = range(N[name])
    from step_15a_make_final import fresh
    from step_9b_make_truth import job
    import step_9c_render_truth as V
    X = fresh("C", b["base"]); pool(job, [(i, X[i], T) for i in I if not (T / f"launch_{i:04d}.npz").exists()], "motion in C")
    pool(V._job, [(T / f"launch_{i:04d}.npz", R) for i in I if not (R / f"launch_{i:04d}.npz").exists()], "recordings", initializer=V._init, initargs=("arena",)); print("RECORDINGS READY", flush=True)


# ---------------------------------------------------------------- errors
def lib(name, folder):
    """One of the versions of the filter program.  They differ only in the impact (see the comments in their slipkf_core.cpp)."""
    s = importlib.util.spec_from_file_location(name, folder / "slipkf.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); assert Path(m.__file__).parent == folder; return m


def numbers(c):
    """Learned numbers of every filter, learned on B: of the three starts the one with the smallest learning error."""
    best = lambda pattern: min((read(p) for p in sorted(ROOT.glob(pattern))), key=lambda r: r["train_error"] if "train_error" in r else r["train_mm"])["numbers"]; k = "" if c == "all_real" else f"_{c}"
    q = dict(ours=best(f"outputs/step3/B_{c}/slip+mu_s?.json"), rolling=best(f"outputs/step3/B_{c}/{ROLL[c]}_s?.json"), rolling_mu=best(f"outputs/step3/B_{c}/roll+mu_s?.json"), imm=best(f"outputs/step3_opponents/B_{c}/imm+mu_s?.json"),
             constant=best(f"outputs/review_constant_slip/constant_sim{k}_s?.json"), forgets=best(f"experiments/review_2026-12-25/spinmem/numbers/forget_{c}_s?.json"), learned_share=best(f"experiments/review_2026-12-25/spinmem/numbers/free_{c}_s?.json"))
    return q | (dict(assumed=best("outputs/review_constant_slip/assumed_sim_s?.json")) if c == "all_real" else {})


def bounce_classes(raw, rec, D):
    """Which bounces matter for a forecast 0.5 s ahead, and did the ball still slide when it reached them?  (True motion; definition of constant_slip/where.py.)
    The bounces that matter lie between now and the target, or are the last one before now.  Sliding: the lowest point moves with more than 10 % of the speed of the ball.
    0 no bounce matters, 1 the ball rolled at all of them, 2 it slid, but only at the first bounce of the launch, 3 it slid at a later bounce."""
    c, o = np.zeros(int(D["nb"].sum()), int), 0
    for r, z, n in zip(raw, rec, D["nb"]):
        b, T, V, w = r["bounces"].reshape(-1, 4)[:, 0], r["t_phys"], r["vel"], 0.03 * r["spin"]; j = np.clip(np.searchsorted(T, b) - 3, 0, len(T) - 1); slide = np.hypot(V[j, 0] - w[j, 1], V[j, 1] + w[j, 0]) > 0.1 * np.maximum(np.hypot(*V[j].T), 1e-6)
        for q in range(n):
            t = z["t_capture"][6 * q]; I = np.r_[np.flatnonzero((b > t) & (b <= t + D["tau"][o + q] + 0.5)), np.flatnonzero(b <= t)[-1:]].astype(int); c[o + q] = 0 if not len(I) else 1 if not slide[I].any() else 3 if (slide[I] & (I > 0)).any() else 2
        o += n
    return c


def _condition(a):
    name, c = a; import immkf, slipkf as K, step_10b_learn as L
    C, M = lib("slipkf_constant", CONST), lib("slipkf_memory", MEMORY); q, E = numbers(c), {}; dev = name == "dev"; ids = L.SPLIT["val"] + L.SPLIT["test"] if dev else list(range(N[name]))
    raw = [np.load(ROOT / "outputs" / L.SETS["C"] / f"launch_{i:04d}.npz" if dev else OUT / name / "raw" / f"launch_{i:04d}.npz") for i in ids]; rec = [L.apply_condition(L.CAM, z, L.CONDITIONS[c], (1000 if dev else NOISE[name]) + i) for i, z in zip(ids, raw)]; D = K.make_data(rec, L.HS3, L.prepare)

    def error(f, D):
        if f in ("constant", "assumed", "ours_again"): C._core.slipkf_mode(dict(ours_again=0, constant=1, assumed=2)[f]); return 1000 * C.launch_rms(q[f if f != "ours_again" else "ours"], D, L.GEO, True)
        if f in ("forgets", "learned_share"): return 1000 * M.launch_rms(q[f], D, L.GEO, True)
        return 1000 * (immkf.launch_rms(q[f], D, L.GEO, False) if f == "imm" else K.launch_rms(q[f], D, L.GEO, f == "ours"))
    for f in q: E[f"{c}|{f}"] = error(f, D)
    same = float(np.nanmax(np.abs(E[f"{c}|ours"] - error("ours_again", D)))); assert same < 1e-6, "the two programs of our filter do not agree"
    if c == "all_real":
        k = bounce_classes(raw, rec, D); E["classes"] = k
        for x in range(4):                                                # the same error, only over the forecasts of one class
            ok = D["ok"] * (k == x)[:, None].astype(np.uint8); d = D | dict(ok=ok, count=np.array([ok[o // 6:o // 6 + n].sum(0) for o, n in zip(D["off"], D["nb"])], D["count"].dtype))
            for f in ("ours", "constant", "forgets", "rolling"): E[f"class{x}|{f}"] = error(f, d)
            E[f"class{x}|count"] = d["count"]
    return E


def errors(name):
    f = OUT / name / "errors.npz"
    if name == "test": verify(); assert all((OUT / name / "raw" / f"launch_{i:04d}.npz").exists() for i in range(N[name])), "recordings are missing"
    assert name == "dev" or not f.exists(), "the errors exist: this is done only once"; f.parent.mkdir(parents=True, exist_ok=True); E = {}; t = time.time()
    with Pool(WORKERS) as p: [E.update(e) for e in p.imap_unordered(_condition, [(name, c) for c in CONDS], chunksize=1)]
    np.savez_compressed(f, **E); print(f"{name}: {len(E['all_real|ours'])} launches, {len([k for k in E if '|' in k and not k.startswith('class')])} pairs of camera and filter, {time.time() - t:.0f} s; not a number in a scored launch: {sum(int((~np.isfinite(E[f'{c}|{m}']) & np.isfinite(E[f'{c}|ours'])).sum()) for c in CONDS for m in ('constant', 'forgets', 'rolling', 'imm'))}", flush=True)


# ---------------------------------------------------------------- tests
def table(name):
    from step_15b_final_test import paired, holm
    res = OUT / name / "result.json"
    if name == "test": verify(); assert not res.exists(), "evaluated already, and this is done only once"
    z = np.load(OUT / name / "errors.npz"); E = {k: z[k] for k in z.files}
    for c in CONDS:                                                       # rule of the final test: a method without a number in a scored launch gets 1000 mm
        F = [k for k in E if k.startswith(c + "|")]; scored = np.any([np.isfinite(E[k]) for k in F], 0)
        for k in F: E[k] = np.where(~np.isfinite(E[k]) & scored, WORST, E[k])
    if name == "dry": print("rehearsal: errors of", len(E["all_real|ours"]), "launches, scored", int(np.isfinite(E["all_real|ours"][:, 1]).sum()), "- no comparison is shown"); return
    say = lambda r: f"{r['mean']:+.1f} mm [{r['lo']:+.1f}, {r['hi']:+.1f}], better in {r['better']} of {r['n']} launches, p = {r['p']:.1e}"; mean = lambda k, h=1: float(np.nanmean(E[k][:, h]))
    P = paired(E["all_real|ours"][:, 1] - E["all_real|constant"][:, 1]); P["confirmed"] = bool(P["p"] < 0.05 and P["hi"] < 0)
    print(f"\n{len(E['all_real|ours'])} launches of C, learned on B, 0.5 s ahead\nPRIMARY TEST: {'CONFIRMED' if P['confirmed'] else 'NOT CONFIRMED'}\n   realistic camera: ours {mean('all_real|ours'):.1f} mm, constant slip {mean('all_real|constant'):.1f} mm, difference {say(P)}")
    S = {f"{c}, against the constant slip": paired(E[f"{c}|ours"][:, 1] - E[f"{c}|constant"][:, 1]) for c in CONDS[1:]} | {"all_real, against the filter that forgets the spin": paired(E["all_real|ours"][:, 1] - E["all_real|forgets"][:, 1]), "all_real, only forecasts for which the ball slid at a later bounce, against the constant slip": paired(E["class3|ours"][:, 1] - E["class3|constant"][:, 1])}
    H = holm({k: r["p"] for k, r in S.items()}); print("\nSECONDARY TESTS (Holm over 6)")
    for k, r in S.items(): r["holm"] = H[k]; r["confirmed"] = bool(H[k] < 0.05 and r["hi"] < 0); print(f"   {'confirmed' if r['confirmed'] else 'NOT confirmed'} (corrected p = {H[k]:.1e}) {k}: {say(r)}")
    print("\nALWAYS REPORTED: mean error in mm, 0.2 / 0.5 / 1.0 s ahead"); M = {k: [mean(k, h) for h in range(3)] for k in E if "|" in k and not k.startswith("class")}
    for c in CONDS: print(f"   {c}: " + "; ".join(f"{k.split('|')[1]} " + " / ".join(f"{x:.1f}" for x in v) for k, v in M.items() if k.startswith(c + "|")))
    print("\nShare of the lead over the rolling filter (+mu) that is lost, 0.5 s ahead (95 % interval over launches)"); G = np.random.default_rng(20270110); share = {}
    for c in CONDS:
        o, r = (E[f"{c}|{k}"][:, 1] for k in ("ours", "rolling_mu")); g = np.isfinite(o); I = G.integers(0, g.sum(), (10000, g.sum()))
        for f in ("constant", "forgets"): x = E[f"{c}|{f}"][:, 1][g] - o[g]; y = (r - o)[g]; b = x[I].mean(1) / y[I].mean(1); share[f"{c}|{f}"] = [float(x.mean() / y.mean()), *map(float, np.percentile(b, (2.5, 97.5)))]; print(f"   {c}, {f}: {100 * share[f'{c}|{f}'][0]:.0f} % [{100 * share[f'{c}|{f}'][1]:.0f}, {100 * share[f'{c}|{f}'][2]:.0f}]")
    print("\nWhere the difference arises (realistic camera, error of a launch over the forecasts of one class)"); K = {}
    for x, t in enumerate(("no bounce matters", "the ball rolled at every bounce that matters", "it slid, but only at the first bounce", "it slid at a later bounce")): n = E[f"class{x}|count"][:, 1]; r = K[t] = paired(E[f"class{x}|ours"][:, 1] - E[f"class{x}|constant"][:, 1]) | dict(forecasts=int(n.sum()), ours=mean(f"class{x}|ours"), constant=mean(f"class{x}|constant"), forgets=mean(f"class{x}|forgets"), rolling=mean(f"class{x}|rolling")); print(f"   {t}: {r['forecasts']} forecasts, ours {r['ours']:.1f}, constant {r['constant']:.1f}, forgets {r['forgets']:.1f}, rolling {r['rolling']:.1f} mm; ours - constant {say(r)}")
    print("\nOther comparisons (described, not tested)"); Q = {f"{a} - {b}, {c}": paired(E[f"{c}|{a}"][:, 1] - E[f"{c}|{b}"][:, 1]) for c in CONDS for a, b in (("ours", "rolling"), ("constant", "rolling"), ("ours", "learned_share"))} | {"ours - assumed, all_real": paired(E["all_real|ours"][:, 1] - E["all_real|assumed"][:, 1])}; [print(f"   {k}: {say(r)}") for k, r in Q.items()]
    res.write_text(json.dumps(dict(evaluated=time.strftime("%F %T %z"), launches=len(E["all_real|ours"]), primary=P, secondary=S, means=M, share_lost=share, classes=K, described=Q), indent=1))


def check():
    """The stored errors of the development launches must come out again, for every filter and camera."""
    errors("dev"); z = np.load(OUT / "dev/errors.npz"); a, b, r = np.load(MEMORY / "cams.npz"), np.load(ROOT / "outputs/review_constant_slip/cams.npz"), np.load(ROOT / "outputs/review_constant_slip/result.npz", allow_pickle=True); w = {}
    for c in CONDS:
        for f, old in dict(ours=a[f"{c}|C|keep"], rolling_mu=a[f"{c}|C|roll+mu"], imm=a[f"{c}|C|imm+mu"], forgets=a[f"{c}|C|forget"], learned_share=a[f"{c}|C|free"], constant=b[f"{c}|C"]).items(): assert (np.isfinite(old) == np.isfinite(z[f"{c}|{f}"])).all(); w[f"{c}|{f}"] = float(np.nanmax(np.abs(old - z[f"{c}|{f}"])))
    w["all_real|assumed"] = float(np.nanmax(np.abs(r["C|assumed"] - z["all_real|assumed"]))); print(f"{len(w)} pairs of camera and filter; largest difference to the stored errors: {max(w.values()):.1e} mm"); assert max(w.values()) < 1e-6


if __name__ == "__main__":
    c, *a = ARGV; dict(check=check, lock=lock, verify=verify, run=run, errors=errors, table=table)[c](*a)
