"""The launches of the locked tests and the learning again, with corrected programs.  Rules: docs/corrected_programs_design.md (written before the first run).  Analysis on known data, no test.
The error and its correction: docs/known_error_impact_time.md.  Locked files and stored results are only read; everything is written to outputs/corrected_programs.

Run from ball_estimation/:  python3 -W ignore -B experiments/corrected_programs_2026-12-30/corrected.py PART
  check WORKERS      learning with the ORIGINAL programs, called from here, must give the stored constants
  learn WORKERS      all learning runs with corrected programs, each in its own process; finished runs are skipped
  final WORKERS      launches of the final test, published constants, original programs (must give the stored errors) and corrected ones
  slip WORKERS       the same for the launches of the test of the constant slip
  real WORKERS       real test hits: published constants for the comparison with the path fit, and all constants that were learned again
  again WORKERS      constants learned again in simulation, on the launches of both locked tests (realistic camera)
  table              all comparisons -> outputs/corrected_programs/result.json"""
import os; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import sys, json, time, shutil, hashlib, subprocess; sys.dont_write_bytecode = True; ARG = sys.argv[1:]; sys.argv = [sys.argv[0], "none"]
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; OUT = R / "outputs/corrected_programs"; sys.path.insert(0, str(R / "experiments/crossing_time_2026-12-30"))
import crossing_time as CT          # limited(): compiles a copy of a program with the correction; real_hits(); best()
read, best, use = CT.read, CT.best, CT.use; Y5, HS = CT.Y5, (0.2, 0.5, 1.0); YEARS, KINDS = ("2026", "2025"), ("rolling", "imm", "forgets", "constant", "ours", "extended"); SLIPS = [0.25 * i for i in range(11)] + [3.0]; CONDS = ("all_real", "ideal", "noise", "all_plane", "dropout_silent_noisy"); PAIRS = ("B_C", "B_B", "B_D", "B_A", "C_C", "A_A")


def correct(M, name): M._core = CT.limited(M, name)
def save(path, text): path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(f".tmp{os.getpid()}"); tmp.write_text(text); tmp.rename(path)
def power(): b = Path("/sys/class/power_supply/BAT0"); return int((b / "capacity").read_text()) >= 30 or (b / "status").read_text().strip() in ("Charging", "Full")


def queue(jobs, workers):
    """Every job is one call of this program in its own process, because the filters are different programs with the same module name."""
    t0 = time.time(); print(f"{len(jobs)} jobs, {workers} at the same time; rules {hashlib.sha256((R / 'docs/corrected_programs_design.md').read_bytes()).hexdigest()[:16]}, started {time.strftime('%F %T')}", flush=True)

    def go(a): return subprocess.run([sys.executable, "-W", "ignore", "-B", __file__, *map(str, a)], capture_output=True, text=True) if power() else None
    with ThreadPoolExecutor(int(workers)) as p:
        F = {p.submit(go, a): a for a in jobs}
        for n, f in enumerate(as_completed(F), 1):
            r = f.result(); a = " ".join(map(str, F[f]))
            if r is None or r.returncode: print(f"{n}/{len(jobs)} FAILED {a}: {'battery' if r is None else r.stderr[-700:]}", flush=True); [x.cancel() for x in F]; sys.exit(1)
            print(f"{n}/{len(jobs)} {r.stdout.strip()}   {(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- learning
def stored(where, kind, j):
    """Published constants of one learning run."""
    S = "experiments/review_2026-12-25/spinmem/numbers"; n = dict(rolling="roll+mu", ours="slip+mu").get(kind)
    if kind.startswith("slip"): r = read(R / f"outputs/slip_sweep/{where}_{kind[4:]}_s{j}.json"); return r["numbers"], 1000 * r["train_error"]
    p = {"2026": dict(rolling="outputs/real_ball/learned_v2/roll+mu_foldall", ours="outputs/real_ball/learned_v2/slip+mu_foldall", imm="outputs/real_ball/learned_imm/imm+mu_foldall", constant="outputs/review_constant_slip/constant_2026", extended="outputs/real_ball_2025/learned_2026/hop+bank+freeze"),
         "2025": dict(rolling="outputs/real_ball_2025/learned/roll", ours="outputs/real_ball_2025/learned/none", imm="outputs/real_ball_2025/fair/own_imm+mu", constant="outputs/review_constant_slip/constant_2025", forgets="outputs/real_ball_2025/memory/forgets", extended="outputs/real_ball_2025/learned/hop+bank+freeze"),
         "sim": dict(rolling=f"outputs/step3/B_all_real/{n}", ours=f"outputs/step3/B_all_real/{n}", imm="outputs/step3_opponents/B_all_real/imm+mu", constant="outputs/review_constant_slip/constant_sim", forgets=f"{S}/forget_all_real")}[where].get(kind)
    if p is None and (where, kind) == ("2026", "forgets"): q = read(R / "experiments/review_2026-12-25/spinmem/real_forget.json"); return q.get("numbers", q), None          # here only the constants of the best start were stored
    r = read(R / f"{p}_s{j}.json"); return r["numbers"], r["train_mm"] if "train_mm" in r else 1000 * r["train_error"]


def one(where, kind, j, program="corrected"):
    """One learning run with the learning program of the paper: 200 steps, start j, exact gradients, all learning hits in one batch (real balls) or batches of 70 of the 350 launches of B (simulation)."""
    j = int(j); out = OUT / ("learned" if program == "corrected" else "check") / f"{where}_{kind}_s{j}.json"; name = f"{program:9s} {where} {kind} start {j}"
    if out.exists(): print(name, "is there"); return
    t = time.time(); real, tmp = where != "sim", OUT / f"tmp/{where}_{kind}_{j}"; cam = None; second = kind == "extended" or where == "2025" and kind in ("rolling", "ours")          # second: the published constants come from test25.py, the program of the extended filter (rounding alone changes the learning, so the same program is used)
    if kind.startswith("slip"): use("experiments/slip_sweep_2026-12-29"); import sweep as W; L, K, RD, group = W.S10, W.K, W.RD, "main"
    elif second: use("experiments/real_ball_2025"); import test25 as Q; L, K, RD, group = Q.S10, Q.K, Q.RD, "extended"
    else:          # the program that made the published constants: spinmem for the filter that forgets the spin, constant_slip for the constant slip, else the main program (imm: folder with the main program and the IMM)
        folder, group = dict(forgets=("experiments/review_2026-12-25/spinmem", "forgets"), constant=("experiments/review_2026-12-27/constant_slip", "constant")).get(kind, (".", "imm")); use(folder); import slipkf as K; assert Path(K.__file__).parent == (R / folder).resolve(); sys.path[1:1] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
        if kind == "constant": K.SPEC.update({n: (*K.SPEC[n][:4], g) for n, g in dict(c_t="all", mu_w="off", rho_n="all", rho_t="all").items()})
        import step_10b_learn as L, real_data as RD
        if kind == "imm": import immkf as K, step_11a_learn_opponents
        assert L.K is K
    if program == "corrected": correct(K, group)          # before the modes are set: they belong to the loaded core
    f = dict(rolling="roll+mu", imm="imm+mu").get(kind, "slip+mu")
    if kind == "constant": K._core.slipkf_mode(1)
    if kind.startswith("slip"): f = W.constant(); K._core.slipkf_place(1); x = float(kind[4:]); L.LO[:], L.HI[:] = W.HERE_LO, W.HERE_HI; L.LO[W.N] = L.HI[W.N] = x
    if second:
        if where == "2026": H, cam, state, _ = Q.old_hits(tmp)
        else: a = read(Y5 / "result.json")["learning_matches"]; H, cam, state, _ = Q.hits(Q.NEW, a, Q.offset(Q.NEW, a), tmp / "slide_learn")
        version, more = Q.V[kind]; f = Q.X.switch(version)
    elif real: H = learning_hits(where, RD)
    if real: L.GEO = RD.GEO; D = RD.build(H, (0.5,))[0]; tr = va = np.arange(len(H)) if not second or more else np.flatnonzero(state == 0); L.BATCH = len(tr)
    else: D, _, tr, va, _ = L.load("B", "all_real", 350); assert L.BATCH == 70
    if cam is not None: D["cam"] = cam
    v, on, r = L.learn(D, tr, va, f, j, 200, 0.08, 1); th = K.to_params(v, on); shutil.rmtree(tmp, ignore_errors=True)
    save(out, json.dumps(dict(where=where, filter=kind, start=j, program=program, n_train=len(tr), train_mm=1000 * r["train_error"], at_bound=r["at_bound"], skipped=r["skipped_steps"], numbers={k: float(th[k]) for k, o in zip(K.NAMES, on) if o}, seconds=time.time() - t), indent=1))
    say = f" (published {stored(where, kind, j)[1] or 0:.2f})"; print(f"{name}: learning error {1000 * r['train_error']:.2f} mm{say}, {time.time() - t:.0f} s")


def learning_hits(y, RD):
    """Learning hits of one event, as in path_fit.event."""
    import glob as G
    if y == "2026": RD.OFFSET, RD.glob = 12.0, G; return RD.load_hits(R / "outputs/real_ball")
    J = read(Y5 / "result.json")
    class names:
        def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(J["learning_matches"]) if (Path(p).parent / f"{k}.npz").exists()]
    RD.OFFSET, RD.glob = J["offset_mm"], names(); return RD.load_hits(Y5)


def check(workers):
    J = [("one", "2025", k, 0, "original") for k in KINDS] + [("one", "sim", k, 0, "original") for k in ("rolling", "ours", "forgets", "constant")] + [("one", "2026", k, 0, "original") for k in ("rolling", "ours", "constant", "imm", "extended")] + [("one", "2026", "slip1.50", 0, "original")]; queue(J, workers)
    for _, w, k, j, _ in J:
        q, (s, e) = read(OUT / f"check/{w}_{k}_s{j}.json"), stored(w, k, j); s = {a: b for a, b in s.items() if b and a in q["numbers"]}; d = max(abs(q["numbers"][a] - b) / max(abs(b), 1e-3) for a, b in s.items()); print(f"   {w} {k} start {j}: {len(s)} constants, largest relative difference to the published ones {d:.1e}, learning error {q['train_mm']:.4f} against {e:.4f} mm"); assert d < 1e-3 and abs(q["train_mm"] - e) < 1e-2, (w, k)
    print("CHECK PASSED: learning with the original programs, called from here, gives the published constants")


def learned(where, kind): return min((read(OUT / f"learned/{where}_{kind}_s{j}.json") for j in range(3)), key=lambda r: r["train_mm"])


# ---------------------------------------------------------------- the launches of the locked tests
FILTERS = ["cv", "imm", "imm+mu", "roll", "roll+E", "roll+mu", "roll+mu+E", "slip", "slip+E", "slip+mu", "slip+mu+E"]
def final_programs():
    sys.path[:0] = [str(R / "experiments"), str(R)]; import step_15b_final_test as F; return F, F.EV


def final_one(pair, c):
    """One file of the final test: published constants, original programs (must repeat the file), then corrected ones.  KalmanNet and GRU do not contain the wrong line: their stored errors are copied.  Networks on a filter were not repeated and are left out."""
    out = OUT / f"final/corrected_{pair}_{c}.json"
    if out.exists(): print(pair, c, "is there"); return
    t = time.time(); F, EV = final_programs(); J = read(F.OUT / f"final_{pair}_{c}.json"); train, test = pair.split("_"); sys.stdout, old = open(os.devnull, "w"), sys.stdout; ids, rec = F.recordings("final", test, c); sys.stdout = old; assert ids == J["ids"]
    a = EV.evaluate(train, c, rec, FILTERS); far = max(np.nanmax(np.abs(np.array(a[m][0]) - np.array(J["errors"][m][0], float))) for m in a); assert set(a) == set(FILTERS) & set(J["errors"]) and far < 1e-5, far
    correct(EV.K, "imm"); correct(EV.I, "imm"); b = EV.evaluate(train, c, rec, FILTERS); J["errors"] |= {m: [np.asarray(x).tolist() for x in e] for m, e in b.items()}; J["errors"] = {m: e for m, e in J["errors"].items() if m in FILTERS or m.startswith(("gru", "knet"))}; save(out, json.dumps(J))
    d = {m: (float(np.nanmean(a[m][0][:, 1])), float(np.nanmean(b[m][0][:, 1])), int((np.abs(b[m][0][:, 1] - a[m][0][:, 1]) > 1).sum()), float(np.nanmax(np.abs(b[m][0][:, 1] - a[m][0][:, 1])))) for m in a}; save(OUT / f"final/change_{pair}_{c}.json", json.dumps(d, indent=1))
    print(f"{pair} {c}: {len(ids)} launches, original programs repeat the file ({far:.0e} mm); " + ", ".join(f"{m} {x:.2f} -> {y:.2f} ({n} launches by more than 1 mm, largest {z:.0f})" for m, (x, y, n, z) in d.items() if m in ("roll+mu", "imm+mu", "slip+mu")) + f"; {time.time() - t:.0f} s")


def slip_programs(corrected):
    """The program of the locked test of the constant slip, with original or corrected filters."""
    sys.path[:0] = [str(R / "experiments/constant_slip_test"), str(R / "experiments"), str(R)]; import locked_test as LT, slipkf, immkf; lib = LT.lib
    if corrected:
        correct(slipkf, "imm"); correct(immkf, "imm")
        def lib2(name, folder): M = lib(name, folder); correct(M, dict(slipkf_constant="constant", slipkf_memory="forgets")[name]); return M
        LT.lib = lib2
    return LT


def slip_one(c, program):
    out = OUT / f"slip/{program}_{c}.npz"
    if out.exists(): print("slip", c, program, "is there"); return
    t = time.time(); LT = slip_programs(program == "corrected"); E = LT._condition(("test", c)); z = np.load(LT.OUT / "test/errors.npz"); far = max(float(np.nanmax(np.abs(E[k] - z[k]))) for k in E if k != "classes")
    assert program == "corrected" or far < 1e-6, far; out.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(out, **E); print(f"slip test, {c}, {program}: " + ", ".join(f"{k.split('|')[1]} {np.nanmean(z[k][:, 1]):.2f} -> {np.nanmean(E[k][:, 1]):.2f}" for k in E if k.startswith(c + "|")) + f"; largest difference to the stored errors {far:.1e} mm; {time.time() - t:.0f} s")


# ---------------------------------------------------------------- constants learned again in simulation
def again_final(test):
    """Launches of the final test, realistic camera, five filters with the constants that were learned again."""
    out = OUT / f"again/final_{test}.npz"
    if out.exists(): print("again", test, "is there"); return
    t = time.time(); F, EV = final_programs(); sys.stdout, old = open(os.devnull, "w"), sys.stdout; ids, rec = F.recordings("final", test, "all_real"); sys.stdout = old; sys.path.insert(0, str(R / "experiments/constant_slip_test")); import locked_test as Z; E = {}
    D = EV.K.make_data(rec, EV.L.HS3, EV.L.prepare); C, M = Z.lib("slipkf_constant", Z.CONST), Z.lib("slipkf_memory", Z.MEMORY); P = dict(slipkf=EV.K, immkf=EV.I, constant=C, forgets=M)
    for program in ("original", "corrected"):
        if program == "corrected": correct(EV.K, "imm"); correct(EV.I, "imm"); correct(C, "constant"); correct(M, "forgets")
        for k in KINDS[:5]:
            for w, th in (("published", min((stored("sim", k, j) for j in range(3)), key=lambda r: r[1])[0]), ("learned again", learned("sim", k)["numbers"])):
                if program == "original" and w == "learned again": continue
                C._core.slipkf_mode(1); E[f"{program}|{w}|{k}"] = 1000 * (EV.I.launch_rms(th, D, EV.L.GEO, False) if k == "imm" else C.launch_rms(th, D, EV.L.GEO, True) if k == "constant" else M.launch_rms(th, D, EV.L.GEO, True) if k == "forgets" else EV.K.launch_rms(th, D, EV.L.GEO, k == "ours"))
    J = read(F.OUT / f"final_B_{test}_all_real.json"); far = max(float(np.nanmax(np.abs(E[f"original|published|{k}"] - np.array(J["errors"][m][0], float)))) for k, m in dict(rolling="roll+mu", ours="slip+mu", imm="imm+mu").items()); assert far < 1e-5 and ids == J["ids"], far
    out.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(out, **E); print(f"final test, launches of {test}, realistic camera: " + ", ".join(f"{k} " + " -> ".join(f"{np.nanmean(E[q + '|' + k][:, 1]):.2f}" for q in ("original|published", "corrected|published", "corrected|learned again")) for k in KINDS[:5]) + f"; {time.time() - t:.0f} s")


def again_slip():
    out = OUT / "again/slip.npz"
    if out.exists(): print("again slip is there"); return
    t = time.time(); LT = slip_programs(True); old = LT.numbers; LT.numbers = lambda c: {k: learned("sim", dict(rolling_mu="rolling").get(k, k))["numbers"] for k in ("ours", "rolling", "rolling_mu", "imm", "constant", "forgets")}; E = LT._condition(("test", "all_real")); z = np.load(LT.OUT / "test/errors.npz")
    out.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(out, **E); print("slip test, realistic camera, learned again: " + ", ".join(f"{k.split('|')[1]} {np.nanmean(z[k][:, 1]):.2f} -> {np.nanmean(E[k][:, 1]):.2f}" for k in E if k.startswith("all_real|")) + f"; {time.time() - t:.0f} s")


# ---------------------------------------------------------------- real test hits
def real_one(group):
    """Test hits of both events with the corrected programs: constants learned again; for the filters of the main program also the comparison with the path fit."""
    out = OUT / f"real/{group}.npz"; Z = {}; t = time.time()
    if out.exists(): print("real", group, "is there"); return
    if group == "main":
        use("experiments/slip_sweep_2026-12-29"); import sweep as W; K, RD, T, Q, LP = W.K, W.RD, W.T, W.Q, W.LP; S = np.load(R / "outputs/review_7/compare_test.npz", allow_pickle=True); core = {"original": K._core}; correct(K, "main"); core["corrected"] = K._core
        def err(k, th, d, slip=None): (W.constant if k == "constant" else lambda: LP.setup("slip"))(); K._core.slipkf_place(1); K._core.slipkf_mode(int(k == "constant")); return 1000 * K.launch_rms(th, d, RD.GEO, k != "rolling", threads=1)
        for y in YEARS:
            H, TH = Q.event(y, "test"); P = {"published": {"rolling": TH["rolling"], "ours": TH["slip"], "constant": TH["constant"]}, "learned again": {k: learned(y, k)["numbers"] for k in ("rolling", "ours", "constant")}}; n = len(H); D, when = RD.build(H, (0.5,)); DD = [RD.build(H, HS)[0], RD.build(H, (0.5,), T.PARTS["after the hit"])[0]]
            K._core = core["corrected"]; [Z.update({f"{y}|{k}": np.concatenate([err(k, P["learned again"][k], d) for d in DD], 1)}) for k in P["published"]]; [Z.update({f"{y}|slip {x:.2f}": np.concatenate([err("constant", learned(y, f"slip{x:.2f}")["numbers"], d) for d in DD], 1)}) for x in SLIPS]
            F = Q.Fits(H, D, when); good = Q.second_wall(H, F); use_ = F.use.copy(); use_[F.f] = good; ok = D["ok"].reshape(-1).astype(bool); mask = lambda o: D | dict(ok=np.ascontiguousarray(o, np.uint8).reshape(D["ok"].shape), count=np.bincount(F.hit, o, n).astype(int)[:, None]); fit = S[f"{y}|after|path fit"]; nb, nr = mask(use_)["count"][:, 0], mask(ok & ~use_)["count"][:, 0]
            for program, w in (("original", "published"), ("corrected", "published"), ("corrected", "learned again")):
                K._core = core[program]
                for k, s in (("ours", "slip"), ("rolling", "rolling"), ("constant", "constant")):
                    a = err(k, P[w][k], mask(use_))[:, 0]; r = err(k, P[w][k], mask(ok & ~use_))[:, 0]; c = np.sqrt((np.where(nb, fit, 0) ** 2 * nb + np.where(nr, r, 0) ** 2 * nr) / np.maximum(nb + nr, 1)); c[nb + nr == 0] = np.nan; Z |= {f"{y}|after|{program}|{w}|{k}": a, f"{y}|then fit|{program}|{w}|{k}": c}
                    if program == "original": d = float(np.nanmax(np.abs(a - S[f"{y}|after|{s}"]))); assert d < 1e-6, (y, k, d)
            Z[f"{y}|after|path fit"] = fit; d = float(np.nanmax(np.abs(Z[f"{y}|then fit|original|published|rolling"] - S[f"{y}|both"]))); assert d < 1e-6, d
    elif group in ("imm", "forgets"):
        use(*(["experiments/review_2026-12-25/spinmem"] if group == "forgets" else ["."])); import slipkf as K; sys.path[1:1] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]; import real_data as RD
        if group == "imm": import immkf as K
        correct(K, group); [Z.update({f"{y}|{group}": 1000 * K.launch_rms(learned(y, group)["numbers"], RD.build(CT.real_hits(y, RD), HS)[0], RD.GEO, group == "forgets", threads=1)}) for y in YEARS]
    else:
        use("experiments/real_ball_2025"); import test25 as Q; correct(Q.K, "extended"); tmp = OUT / "tmp/extended_test"; v = Q.V["extended"][0]
        for y in YEARS:
            if y == "2026": H, cam, kind, _ = Q.hits(Q.T.NEW, sorted(p.stem for p in (Q.T.NEW / "fits").glob("2026-*.npz")), 12.0, tmp / y)
            else: J = read(Q.NEW / "result.json"); H, cam, kind, _ = Q.hits(Q.NEW, J["test_matches"], J["offset_mm"], tmp / y)
            f = Q.X.switch(v); e = []
            for z in (0, 1): q = [h for h, x in zip(H, kind) if x == z]; D = Q.RD.build(q, HS)[0]; D["cam"] = cam[kind == z]; e.append(1000 * Q.K.launch_rms(learned(y, "extended")["numbers"], D, Q.RD.GEO, True, threads=1)); Z |= {f"{y}|match|{z}": np.array([h["match"] for h in q])}
            Z |= {f"{y}|extended": e[0], f"{y}|extended, sliding": e[1]}
        shutil.rmtree(tmp, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(out, **Z); print(f"real test hits, {group}, learned again: " + "; ".join(f"{k} {np.nanmean(v[:, 1]):.2f}" for k, v in Z.items() if v.ndim == 2 and "slip " not in k) + f"; {time.time() - t:.0f} s")


# ---------------------------------------------------------------- all comparisons
def answer(q): return "better" if q["high"] < 0 and q["p"] < .05 else "worse" if q["low"] > 0 else "no clear difference"
def line(q): return f"{q['difference']:+.1f} [{q['low']:+.1f}, {q['high']:+.1f}] {q['answer']}"
def show(C): [print(f"   {'CHANGED ' if len({q['answer'] for q in c.values()}) > 1 else ''}{n}: " + "; ".join(f"{w} {line(q)}" for w, q in c.items())) for n, c in C.items()]


def table_sim():
    """Both locked tests in simulation: published, corrected programs with the published constants, corrected programs with constants that were learned again (realistic camera only)."""
    from types import SimpleNamespace as S
    F, EV = final_programs(); stats = read(F.OUT / "final_stats.json"); pub = lambda r, h=None: dict(difference=r["mean"], low=r["lo"], high=r["hi"], p=r["p"] if h is None else h, launches=r["n"], better=r["better"]); C = {}
    def add(name, **q): C[name] = {w.replace("_", " "): v | dict(answer=answer(v)) for w, v in q.items()}
    print("########## FINAL TEST, corrected programs, published constants; the unchanged statistics program of the test (the catching test is not part of it)"); old = F.OUT; F.OUT, F.catch_test = OUT / "final", lambda *a, **k: None; F.stats(S(name="corrected")); new = read(OUT / "final/corrected_stats.json"); F.OUT = old
    A = {k: np.load(OUT / f"again/final_{k}.npz") for k in "CBD"}; g = lambda s, a, b: F.paired(A[s][f"corrected|learned again|{a}"][:, 1] - (b if isinstance(b, np.ndarray) else A[s][f"corrected|learned again|{b}"][:, 1])); knet = F.load("final", "B_C", "all_real")[0]["knet"][:, 1]
    add("final test, C, realistic camera: ours - rolling (primary)", published=pub(stats["primary"]), corrected=pub(new["primary"]), learned_again=pub(g("C", "ours", "rolling")))
    R1 = {"C, all_real, against KalmanNet": g("C", "ours", knet), "B, all_real": g("B", "ours", "rolling"), "D, all_real": g("D", "ours", "rolling")}
    for n, r in new["secondary"].items(): q = dict(published=pub(stats["secondary"][n], stats["secondary"][n]["p_holm"]), corrected=pub(r, r["p_holm"])); add(f"final test, {n}: ours - {'KalmanNet' if 'Kalman' in n else 'rolling'}", **q, **(dict(learned_again=pub(R1[n])) if n in R1 else {}))
    sys.path.insert(0, str(R / "experiments/constant_slip_test")); import locked_test as LT; res = read(LT.OUT / "test/result.json"); (OUT / "slip/corrected").mkdir(exist_ok=True); E = {}; [E.update({k: v for k, v in np.load(OUT / f"slip/corrected_{c}.npz").items()}) for c in CONDS]; np.savez_compressed(OUT / "slip/corrected/errors.npz", **E); LT.OUT = OUT / "slip"
    print("\n########## TEST OF THE CONSTANT SLIP, corrected programs, published constants; the unchanged statistics program of the test"); LT.table("corrected"); new = read(OUT / "slip/corrected/result.json"); z = np.load(OUT / "again/slip.npz"); g = lambda a, b, k="all_real": F.paired(z[f"{k}|{a}"][:, 1] - z[f"{k}|{b}"][:, 1])
    add("constant-slip test, C, realistic camera: ours - constant (primary)", published=pub(res["primary"]), corrected=pub(new["primary"]), learned_again=pub(g("ours", "constant"))); R2 = {"all_real, against the filter that forgets the spin": g("ours", "forgets"), "all_real, only forecasts for which the ball slid at a later bounce, against the constant slip": g("ours", "constant", "class3")}
    for n, r in new["secondary"].items(): add(f"constant-slip test, {n}", published=pub(res["secondary"][n], res["secondary"][n]["holm"]), corrected=pub(r, r["holm"]), **(dict(learned_again=pub(R2[n])) if n in R2 else {}))
    M = {}; ch = {}
    for p in PAIRS:
        for c in CONDS: M[f"{p} {c}"] = {m: v[:2] for m, v in read(OUT / f"final/change_{p}_{c}.json").items()}; ch[f"{p} {c}"] = {m: v[2:] for m, v in read(OUT / f"final/change_{p}_{c}.json").items()}
    L = {}; mean = lambda x: float(np.nanmean(x[:, 1]))
    for s in "CBD": L[f"final test, {s}"] = {k: [mean(A[s][f"original|published|{k}"]), mean(A[s][f"corrected|published|{k}"]), mean(A[s][f"corrected|learned again|{k}"])] for k in KINDS[:5]}
    old = np.load(R / "outputs/constant_slip_test/test/errors.npz"); L["constant-slip test, C"] = {k: [mean(old[f"all_real|{k}"]), mean(E[f"all_real|{k}"]), mean(z[f"all_real|{k}"])] for k in KINDS[:5]}; share = lambda e: float((np.nanmean(e["all_real|constant"][:, 1] - e["all_real|ours"][:, 1])) / np.nanmean(e["all_real|rolling"][:, 1] - e["all_real|ours"][:, 1])); slip = {f"{c}|{k}": [mean(old[f"{c}|{k}"]), mean(E[f"{c}|{k}"])] for c in CONDS for k in ("ours", "rolling", "imm", "constant", "forgets")}
    print("\n########## COMPARISONS THAT COUNT (published / corrected programs / learned again)"); show(C); worst = max(((abs(v[1] - v[0]), n, m, *v) for n, q in M.items() for m, v in q.items())); print(f"largest change of a mean 0.5 s ahead in the final test (corrected programs, published constants): {worst}"); print("mean errors, realistic camera: published / corrected / learned again:"); [print(f"   {n}: " + ", ".join(f"{k} " + " / ".join(f"{x:.2f}" for x in v) for k, v in q.items())) for n, q in L.items()]
    save(OUT / "table_sim.json", json.dumps(dict(comparisons=C, final_means=M, final_changes=ch, slip_means=slip, learned_again=L, share_lost_by_constant=[share(old), share(E), share(z)]), indent=1))


def table_real():
    """Real test hits of both events: the same three versions."""
    use("experiments/slip_sweep_2026-12-29"); import sweep as W; T = W.T; Z, N, S = {}, {}, np.load(R / "outputs/review_7/compare_test.npz", allow_pickle=True); [Z.update({k: v for k, v in np.load(CT.OUT / f"{p}.npz").items()}) for p in ("main", "imm", "forgets", "extended")]; [N.update({k: v for k, v in np.load(OUT / f"real/{p}.npz", allow_pickle=True).items()}) for p in ("main", "imm", "forgets", "extended")]
    C, J = {}, {}; pic = read(R / "outputs/all_methods/slip_amount.json"); num = lambda q: {k: float(q[k]) for k in ("difference", "low", "high", "p")} | {k: int(q[k]) for k in ("hits", "hits_better", "matches", "matches_better")}
    def cmp(a, b, m, two=False):
        q = num(T.compare(a, b, m))
        if two: from scipy.stats import wilcoxon; d = a - b; q["p"] = float(wilcoxon(d[np.isfinite(d)]).pvalue)
        return q | dict(answer=answer(q))
    for y in YEARS:
        m = CT.STORED[f"{y}|match"]; V = {"published": {k: Z[f"{y}|{k}|original"][:, :3] for k in KINDS}, "corrected": {k: Z[f"{y}|{k}|limited"][:, :3] for k in KINDS}, "learned again": {k: N[f"{y}|{k}"][:, :3] for k in KINDS}}; J[y] = dict(means={w: {k: np.nanmean(e, 0).tolist() for k, e in v.items()} for w, v in V.items()})
        for a, b in [(k, "rolling") for k in KINDS[1:]] + [("ours", k) for k in ("imm", "forgets", "constant")]: C[f"{y}: {a} - {b}"] = {w: cmp(v[a][:, 1], v[b][:, 1], m) for w, v in V.items()}
        P = {"published": "original|published", "corrected": "corrected|published", "learned again": "corrected|learned again"}; C[f"{y}: after the hit, path fit - ours"] = {w: cmp(N[f"{y}|after|path fit"], N[f"{y}|after|{q}|ours"], m, True) for w, q in P.items()}
        J[y]["after"] = {w: {k: float(np.nanmean(N[f"{y}|after|{q}|{k}"])) for k in ("ours", "rolling", "constant")} | {"path fit": float(np.nanmean(N[f"{y}|after|path fit"]))} for w, q in P.items()}; J[y]["then fit"] = {w: {k: float(np.nanmean(N[f"{y}|then fit|{q}|{k}"])) for k in ("ours", "rolling")} for w, q in P.items()}
        J[y]["lost_by_forgetting"] = {w: float(np.nanmean(v["forgets"][:, 1] - v["ours"][:, 1]) / np.nanmean(v["rolling"][:, 1] - v["ours"][:, 1])) for w, v in V.items()}; J[y]["learned"] = {k: dict(train_mm=[read(OUT / f"learned/{y}_{k}_s{j}.json")["train_mm"] for j in range(3)], published=stored(y, k, 0)[1] and [stored(y, k, j)[1] for j in range(3)], numbers=learned(y, k)["numbers"]) for k in KINDS}
        o = J[y]["sweep"] = {}
        for name, c in (("all", 1), ("after", 3)):
            E = np.array([N[f"{y}|slip {x:.2f}"][:, c] for x in SLIPS]); L = N[f"{y}|constant"][:, c]; b, place = W.lowest(E, m); q = o[name] = dict(slip=SLIPS, learning_error=[learned(y, f"slip{x:.2f}")["train_mm"] for x in SLIPS], mean=[float(np.nanmean(v)) for v in E], learned=float(np.nanmean(L)), lowest=SLIPS[b], lowest_interval=place, lowest_against={str(x): cmp(E[b], E[SLIPS.index(x)], m) for x in (0.0, 1.0, 3.0)})
            lo, _, hi = pic[y]["balls"]; q["valley"] = all(r["high"] < 0 for r in q["lowest_against"].values()); q["fits_pictures"] = bool(place[0] <= hi and place[1] >= lo)
            print(f"{y}, 12 fixed slips learned again, {'all forecasts' if name == 'all' else 'after the hit'}: " + " ".join(f"{x:.2f}:{v:.1f}" for x, v in zip(SLIPS, q["mean"])) + f" | learned {q['learned']:.1f} | lowest {SLIPS[b]:.2f} {place} | minus 0 / 1 / 3: " + " / ".join(line(r) for r in q["lowest_against"].values()) + f" | rules {q['valley']}, {q['fits_pictures']}")
        J[y]["forgets_against_1"] = cmp(N[f"{y}|forgets"][:, 1], N[f"{y}|slip 1.00"][:, 1], m)
        print(f"{y}, mean error 0.5 s ahead, published / corrected / learned again: " + ", ".join(f"{k} " + " / ".join(f"{J[y]['means'][w][k][1]:.2f}" for w in V) for k in KINDS) + "; forgets minus slip fixed at 1.0, learned again: " + line(J[y]["forgets_against_1"]) + "; after the hit: " + "; ".join(f"{w} " + ", ".join(f"{k} {x:.1f}" for k, x in q.items()) for w, q in J[y]["after"].items()) + "; then path fit: " + "; ".join(f"{w} " + ", ".join(f"{k} {x:.1f}" for k, x in q.items()) for w, q in J[y]["then fit"].items()) + "; gain lost by forgetting " + " / ".join(f"{100 * x:.0f} %" for x in J[y]["lost_by_forgetting"].values()))
        s = N[f"{y}|match|1"]; e = N[f"{y}|extended, sliding"][:, 1]; J[y]["sliding"] = [int(np.isfinite(e).sum()), float(np.nanmean(e))]; print(f"   extended filter on {np.isfinite(e).sum()} balls that still slide before the wall, learned again: {np.nanmean(e):.1f} mm")
    print("COMPARISONS THAT COUNT (published / corrected programs / learned again)"); show(C); save(OUT / "table_real.json", json.dumps(dict(comparisons=C, years=J), indent=1))


def table():
    for part in ("table_real", "table_sim"): r = subprocess.run([sys.executable, "-W", "ignore", "-B", __file__, part], capture_output=True, text=True); print(r.stdout, flush=True); assert r.returncode == 0, r.stderr[-1500:]
    A, B = read(OUT / "table_real.json"), read(OUT / "table_sim.json"); C = A["comparisons"] | B["comparisons"]; bad = [n for n, c in C.items() if len({q["answer"] for q in c.values()}) > 1]; rules = {f"{y}, {w}": [A["years"][y]["sweep"][w][k] for k in ("valley", "fits_pictures")] for y in YEARS for w in ("all", "after")}
    print(f"##########\n{len(C)} comparisons, {sum(len(c) for c in C.values()) - len(C)} repetitions with corrected programs; answers that changed: {len(bad)} {bad}\nreading rules of the sweep, learned again: {rules}"); save(OUT / "result.json", json.dumps(dict(made=time.strftime("%F %T"), rules_sha256=hashlib.sha256((R / "docs/corrected_programs_design.md").read_bytes()).hexdigest(), changed=bad, comparisons=C, real=A["years"], sim={k: v for k, v in B.items() if k != "comparisons"}), indent=1))


if __name__ == "__main__":
    P, W = ARG[0], ARG[1] if len(ARG) > 1 else 3
    if P == "one": one(*ARG[1:])
    elif P == "check": check(W)
    elif P == "learn": queue([("one", y, k, j) for j in range(3) for y in YEARS for k in KINDS] + [("one", "sim", k, j) for j in range(3) for k in ("imm", "constant", "forgets", "ours", "rolling")] + [("one", y, f"slip{x:.2f}", j) for j in range(3) for y in YEARS for x in SLIPS], W)
    elif P == "final": queue([("final_one", p, c) for p in PAIRS for c in CONDS], W)
    elif P == "slip": queue([("slip_one", c, q) for c in CONDS for q in ("original", "corrected")], W)
    elif P == "again": queue([("again_final", s) for s in "CBD"] + [("again_slip",)], W)
    elif P == "real": queue([("real_one", g) for g in ("main", "imm", "forgets", "extended")], W)
    elif P in ("final_one", "slip_one", "again_final", "again_slip", "real_one", "table_sim", "table_real", "table"): globals()[P](*ARG[1:])
