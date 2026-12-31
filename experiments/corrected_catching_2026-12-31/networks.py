"""The networks that stand on a filter, learned again on the corrected filters.  Rules: docs/corrected_catching_design.md, part B (written before the first run).  An analysis of known data, no test.  Locked files and stored results are only read.
The learning programs are the unchanged ones of the paper (experiments/step_11f_residual.py, step_13c_repeat_test.py, real_ball_2025/net25.py and net_fair.py); only the folder for the output and the core of the filter are other ones.
Run from ball_estimation/:  python3 -W ignore -B experiments/corrected_catching_2026-12-31/networks.py PART
  all [WORKERS]               every job below in its own process; finished jobs are skipped
  real YEAR BASE PROGRAM      YEAR 2025|2026, BASE roll|slip, PROGRAM tested|corrected: all networks of net_fair.py, weights are stored.  tested: must repeat the stored errors of every hit
  few                         few hits, rolling filter (net25.py small), corrected
  learn CAMERA BASE           simulation: learned on B, three seeds, corrected
  repeat                      simulation: network on the slip filter with the test for repeated images, corrected
  eval PAIR CAMERA PROGRAM    launches of the final test (PAIR B_C, B_B, B_D, B_A) or the development launches (dev_C).  tested: the stored networks must repeat the stored errors
  table                       all comparisons -> outputs/corrected_networks/result.json"""
import os; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import sys, json, time, hashlib, subprocess; sys.dont_write_bytecode = True; ARG = sys.argv[1:]; sys.argv = [sys.argv[0], "none"]
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; OUT = R / "outputs/corrected_networks"; Y5 = R / "outputs/real_ball_2025"; sys.path.insert(0, str(R / "experiments/crossing_time_2026-12-30")); import crossing_time as CT          # limited(): compiles a copy of a program with the correction
CAMERAS = ("all_real", "ideal", "noise", "all_plane", "dropout_silent_noisy"); BASES = ("roll+mu", "slip+mu"); read = lambda p: json.loads(Path(p).read_text())
COLUMNS = [("B_C", c) for c in CAMERAS] + [("B_D", "all_real"), ("B_B", "all_real"), ("B_A", "all_real")]; MORE = [(p, c) for p in ("B_B", "B_D") for c in CAMERAS[1:4]]          # the eight columns of the table of the final test; more combinations for the claim "adds little" (slip filter only)
def correct(M): M._core = CT.limited(M, "imm")
def power(): b = Path("/sys/class/power_supply/BAT0"); return int((b / "capacity").read_text()) >= 30 or (b / "status").read_text().strip() in ("Charging", "Full")


# ---------------------------------------------------------------- real balls
def run_real(name, marks, where, program, argv):
    """Runs an unchanged learning program with other output and, if wished, with the corrected core.  marks: [(text of the program, new text)]"""
    f = R / "experiments/real_ball_2025" / name; s = f.read_text()
    for a, b in marks: assert s.count(a) == 1, a; s = s.replace(a, b)
    where.mkdir(parents=True, exist_ok=True); sys.argv = [str(f), *argv]; G = {"__name__": "__main__", "__file__": str(f), "_OUT": where, "_CORE": correct if program == "corrected" else lambda M: None}; exec(compile(s, str(f), "exec"), G); return G


def real(year, base, program):
    where = OUT / f"real_{program}"; done = where / f"{year}_{base}.json"; t = time.time()
    if done.exists(): print(f"real {year} {base} {program} is there"); return
    keep = "_run = run\ndef run(tr, va, seed, tag, start=None, lr=6e-3): c = _run(tr, va, seed, tag, start, lr); torch.save(c, OUT / f\"{EV}_{tag}{'_slip' if SL else ''}_s{seed}.pt\"); return c\n\n\n"
    G = run_real("net_fair.py", [('OUT = NEW / "net_fair"; OUT.mkdir(exist_ok=True); VAL = {}', "OUT = _OUT; VAL = {}; _CORE(K)"), ('if __name__ == "__main__":', keep + 'if __name__ == "__main__":')], where, program, [year] + ["slip"] * (base == "slip")); far = {}
    if program == "tested":          # check B2: every hit, every seed
        for f in sorted(where.glob(f"{year}_*.npy")):
            if ("_slip" in f.name) == (base == "slip"): a, b = np.load(f), np.load(Y5 / "net_fair" / f.name); assert (np.isnan(a) == np.isnan(b)).all(); far[f.stem] = float(np.nanmax(np.abs(a - b)))
        assert len(far) == (4 if base == "slip" else 3); print("CHECK B2: largest difference to the stored errors of the single hits (mm):", {k: f"{v:.1e}" for k, v in far.items()}, "PASSED" if max(far.values()) < 1e-3 else "FAILED", flush=True)
    done.write_text(json.dumps(dict(validation=G["VAL"], repeats_stored=far, seconds=time.time() - t), indent=1)); print(f"real {year} {base} {program}: {time.time() - t:.0f} s")


def few():
    where = OUT / "real_corrected"; done = where / "few.json"; t = time.time()
    if done.exists(): print("few is there"); return
    run_real("net25.py", [('OUT = NEW / "net"; OUT.mkdir(exist_ok=True)', "OUT = _OUT"), ('if A[0] == "small":', '_CORE(K)\nif A[0] == "small":')], where, "corrected", ["small"]); done.write_text(json.dumps(dict(seconds=time.time() - t))); print(f"few hits: {time.time() - t:.0f} s")


# ---------------------------------------------------------------- simulation
def programs(): sys.path[:0] = [str(R / "experiments"), str(R)]; import step_15b_final_test as F; return F, F.EV


def learn(camera, base): F, EV = programs(); correct(EV.K); EV.R.OUT = OUT / "sim"; EV.R.train("B", camera, base, 3)


def repeat():
    F, EV = programs(); T = F.RT; correct(EV.K); correct(EV.I); q = T.noise_table(); T.noise_table = lambda: q; T.OUT = OUT / "sim_repeat"; T.residual("slip+mu")


def evaluate(pair, camera, program):
    out = OUT / f"eval/{pair}_{camera}_{program}.npz"; t = time.time()
    if out.exists(): print("eval", pair, camera, program, "is there"); return
    F, EV = programs(); T = F.RT; S = EV.R; train, test = ("B", pair[2:]) if pair[0] == "B" else ("B", "C"); say, sys.stdout = sys.stdout, open(os.devnull, "w"); ids, rec = F.recordings("dev" if pair == "dev_C" else "final", test, camera); sys.stdout = say; E = {}; names = [f"res({b})" for b in (BASES if (pair, camera) not in MORE else BASES[1:])]
    if program == "corrected": correct(EV.K); correct(EV.I); old = EV.files; EV.files = lambda tr, c, m: [OUT / "sim" / f"{tr}_{c}_{m[4:-1]}_s{k}.pt" for k in range(3)] if m.startswith("res(") else old(tr, c, m)
    trace, seen = S.trace, {}          # the three seeds stand on the same filter: its readings are calculated once
    def once(numbers, slip, recs, D, *a): k = (json.dumps(numbers, sort_keys=True), slip, id(recs)); seen.setdefault(k, None); seen[k] = trace(numbers, slip, recs, D, *a) if seen[k] is None else seen[k]; return seen[k]
    S.trace = once; E = EV.evaluate(train, camera, rec, ["roll+mu", "slip+mu", *names]); assert all(len(E[n]) == 3 for n in names)
    if (pair, camera) == ("B_C", "dropout_silent_noisy"):          # with the test for repeated images (step_13c): slip filter, and the network on it
        q, num = T.noise_table()[camera], T.numbers("slip+mu", camera); C = T.cleaned(rec, "slip+mu", num, q, T.FACTOR); D = EV.K.make_data(C, EV.L.HS3, EV.L.prepare); folder = (T.OUT if program == "tested" else OUT / "sim_repeat") / "residual"; E["slip+mu (test)"] = [T.rms("slip+mu", num, D)]; E["res(slip+mu) (test)"] = [EV.launch_error(S.predict(p, C, D)[0], D) for p in sorted(folder.glob(f"B_{camera}_slip+mu_s?.pt"))]; assert len(E["res(slip+mu) (test)"]) == 3
    far = 0.0
    if program == "tested":          # check B1
        J = read(R / "outputs/step4/B_C_test.json")["conditions"][camera] if pair == "dev_C" else read(F.OUT / f"final_{pair}_{camera}.json")["errors"]
        for m, e in E.items(): b = np.array(J[m], float); a = np.array(e) if len(b) == len(e) else np.mean(e, 0)[None]; far = max(far, float(np.nanmax(np.abs(a - b))))
        assert far < 2e-5, far
    out.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(out, ids=np.array(ids), **{m: np.array(e) for m, e in E.items()}); print(f"eval {pair} {camera} {program}: {len(ids)} launches, " + ", ".join(f"{m} {np.nanmean(np.array(e)[:, :, 1]):.2f}" for m, e in E.items() if program == "tested") + (f"; largest difference to the stored errors {far:.0e} mm" if program == "tested" else "finished") + f"; {time.time() - t:.0f} s")


# ---------------------------------------------------------------- all jobs
def everything(workers):
    A = [("real", y, b, "tested") for b in ("roll", "slip") for y in ("2026", "2025")] + [("few",)] + [("real", y, b, "corrected") for b in ("roll", "slip") for y in ("2026", "2025")] + [("learn", c, b) for c in CAMERAS for b in BASES] + [("repeat",)]; B = [("eval", p, c, q) for q in ("tested", "corrected") for p, c in COLUMNS + MORE + [("dev_C", "all_real")]]; t0 = time.time(); fail = []
    print(f"{time.strftime('%F %T')}: {len(A) + len(B)} jobs, {workers} at the same time; rules {hashlib.sha256((R / 'docs/corrected_catching_design.md').read_bytes()).hexdigest()[:16]}", flush=True)
    def go(a): return subprocess.run(["nice", "-n", "5", sys.executable, "-W", "ignore", "-B", __file__, *a], capture_output=True, text=True) if power() else None
    for J in (A, B):          # the evaluation needs all networks
        with ThreadPoolExecutor(workers) as p:
            F = {p.submit(go, a): a for a in J}
            for f in as_completed(F):
                r = f.result(); print(f"--- {time.strftime('%H:%M:%S')} {' '.join(F[f])}, {(time.time() - t0) / 60:.0f} min\n{'battery below 30 %' if r is None else r.stdout.strip()}", flush=True)
                if r is None or r.returncode: fail.append(F[f]); print("FAILED", "" if r is None else r.stderr[-900:], flush=True); [x.cancel() for x in F]
        if fail: sys.exit(1)
    print("ALL DONE", flush=True)


# ---------------------------------------------------------------- comparisons (written on 2026-12-31 before any result of a corrected network was looked at)
def table():
    """Tested: the stored results behind the paper.  Corrected: corrected filters and the networks learned on them.  Real balls: T.compare (bootstrap over whole matches); simulation: the bootstrap of the final test."""
    sys.path[:0] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]; import real_test as T, step_15b_final_test as F; Z = np.load(R / "outputs/crossing_time/main.npz"); STORED = np.load(R / "outputs/all_methods/real.npz", allow_pickle=True); J = dict(real={}, simulation={}, answers={}); C, S = OUT / "real_corrected", OUT / "real_tested"; info = lambda y, b, q: read(OUT / f"real_{q}/{y}_{b}.json")
    B2 = {f"{y} {b}": max(info(y, b, "tested")["repeats_stored"].values()) for y in ("2026", "2025") for b in ("roll", "slip")}; assert max(B2.values()) < 1e-3, B2; B1 = [OUT / f"eval/{p}_{c}_tested.npz" for p, c in COLUMNS + MORE + [("dev_C", "all_real")]]; assert all(f.exists() for f in B1); print(f"CHECK B1 passed in all {len(B1)} combinations (inside of eval); CHECK B2 passed: largest difference {max(B2.values()):.1e} mm")
    answer = lambda q: "better" if q["high"] < 0 else "worse" if q["low"] > 0 else "no clear difference"; show = lambda q: f"{q['difference']:+6.2f} [{q['low']:+6.2f}, {q['high']:+6.2f}] {answer(q)}"
    def note(name, a, b): J["answers"][name] = dict(tested=answer(a), corrected=answer(b), same=answer(a) == answer(b)); print(f"   {name:78s} {show(a):52s} -> {show(b):52s} {'' if answer(a) == answer(b) else '<== CHANGED'}")
    for y, few in (("2026", "90"), ("2025", "40")):
        m = STORED[f"{y}|match"]; E = {}; o = J["real"][y] = dict(mean={}, seeds={}, way={}, compare={}); print(f"===== Real balls {y}: mean error at 0.2 / 0.5 / 1.0 s, tested -> corrected; scatter of the three seeds at 0.5 s")
        for q, folder, filt in (("tested", None, "original"), ("corrected", C, "limited")):
            fair = folder or Y5 / "net_fair"; V = {b: {k: float(np.mean(v)) for k, v in info(y, b, q)["validation"].items()} for b in ("roll", "slip")}; way = {b: min(("pooled", "tuned"), key=lambda k: V[b][k]) for b in V}; o["way"][q] = dict(validation=V, chosen=way)
            if q == "tested": assert way["roll"] == {"2025": "tuned", "2026": "pooled"}[y], way
            N = {"network on rolling, few": np.load((folder or Y5 / "net") / f"{y}_{few}.npy")[None], "network on rolling, many": np.load(fair / f"{y}_{way['roll']}.npy"), "network on rolling, only the other event": np.load(fair / f"{y}_other.npy"), "network on slip, few": np.load(fair / f"{y}_own_slip.npy"), "network on slip, many": np.load(fair / f"{y}_{way['slip']}_slip.npy")}
            E[q] = {"rolling": Z[f"{y}|rolling|{filt}"][:, :3], "slip": Z[f"{y}|ours|{filt}"][:, :3]} | {k: np.mean(v, 0) for k, v in N.items()}; o["mean"][q] = {k: np.nanmean(e, 0).tolist() for k, e in E[q].items()}; o["seeds"][q] = {k: [float(np.nanmean(x[:, 1])) for x in v] for k, v in N.items() if len(v) > 1}; assert all(len(e) == len(m) for e in E[q].values())
        for k in E["tested"]: print(f"   {k:42s}" + "   ".join(f"{a:6.2f} -> {b:6.2f}" for a, b in zip(*(o["mean"][q][k] for q in ("tested", "corrected")))) + ("" if k not in o["seeds"]["tested"] else "   seeds " + " -> ".join(str([round(v, 1) for v in o["seeds"][q][k]]) for q in ("tested", "corrected")))); 
        print("   chosen way for many hits:", {q: o["way"][q]["chosen"] for q in o["way"]})
        L = [("slip", f"network on rolling, {w}", 1) for w in ("few", "many", "only the other event")] + [("network on slip, few", "network on rolling, few", 1), ("network on slip, many", "network on rolling, many", 1), ("network on slip, few", "slip", 1), ("network on slip, many", "slip", 1)] + ([("slip", "network on rolling, many", 2)] if y == "2025" else []) + [(k, "rolling", 1) for k in E["tested"] if k.startswith("network") and "other" not in k]
        for a, b, j in L:
            r = {q: {k: float(v) for k, v in T.compare(E[q][a][:, j], E[q][b][:, j], m).items() if k in ("difference", "low", "high", "matches_better")} for q in E}; o["compare"][f"{a} minus {b}, {(0.2, 0.5, 1.0)[j]} s"] = r; note(f"{y}: {a} minus {b}, {(0.2, 0.5, 1.0)[j]} s", r["tested"], r["corrected"])
    print("===== Simulation, 0.5 s ahead, learned on B"); M = J["simulation"]; M["mean"], M["seeds"], M["compare"] = {}, {}, {}
    boot = lambda d: dict(zip(("difference", "low", "high"), map(float, F.boot(d[np.isfinite(d)], 20270110)))); little = lambda q: -F.LITTLE < q["low"] and q["high"] < F.LITTLE; mean3 = lambda e: np.mean(np.array(e), 0)
    for p, c in COLUMNS + MORE + [("dev_C", "all_real")]:
        t = read(R / "outputs/step4/B_C_test.json")["conditions"][c] if p == "dev_C" else read(F.OUT / f"final_{p}_{c}.json")["errors"]; z = np.load(OUT / f"eval/{p}_{c}_corrected.npz"); ks = [k for k in z.files if k != "ids"]; old = np.load(OUT / f"eval/{p}_{c}_tested.npz"); assert list(old["ids"]) == list(z["ids"]); A, B = ({k: mean3(old[k]) for k in ks}, {k: mean3(z[k]) for k in ks})
        for k in ks: ref = np.array(t[k], float); ref = mean3(ref); assert np.nanmax(np.abs(ref - A[k])) < 2e-5, (p, c, k)
        M["mean"][f"{p} {c}"] = {k: [float(np.nanmean(A[k][:, 1])), float(np.nanmean(B[k][:, 1]))] for k in ks}; M["seeds"][f"{p} {c}"] = {k: [[float(np.nanmean(x[:, 1])) for x in q[k]] for q in (old, z)] for k in ks if k.startswith("res")}; print(f"   {p} {c:21s} " + "; ".join(f"{k} {a:.2f} -> {b:.2f}" for k, (a, b) in M["mean"][f"{p} {c}"].items()))
        def cmp(name, a, b, both=False):
            r = [boot(q[a][:, 1] - q[b][:, 1]) for q in (A, B)]; M["compare"][f"{p} {c}: {name}"] = r
            if both: J["answers"][f"{p} {c}: {name}"] = dict(tested=little(r[0]), corrected=little(r[1]), same=little(r[0]) == little(r[1])); print(f"      {name}: {show(r[0])} -> {show(r[1])}; within 4 mm: {little(r[0])} -> {little(r[1])}{'' if little(r[0]) == little(r[1]) else ' <== CHANGED'}")
            else: note(f"{p} {c}: {name}", *r)
        if (p, c) in (("B_C", "all_real"), ("dev_C", "all_real")): cmp("slip filter minus network on rolling", "slip+mu", "res(roll+mu)")
        if p in ("B_C", "B_B", "B_D") and c != CAMERAS[4]: cmp("network on slip minus slip filter", "res(slip+mu)", "slip+mu", True)
        if (p, c) == ("B_C", CAMERAS[4]): cmp("network on slip minus slip filter", "res(slip+mu)", "slip+mu"); cmp("with the test for repeated images: network on slip minus slip filter", "res(slip+mu) (test)", "slip+mu (test)", True)
    n = len(J["answers"]); bad = [k for k, v in J["answers"].items() if not v["same"]]; J["changed"] = bad; print(f"===== {n} comparisons, {len(bad)} change their answer: {bad}"); (OUT / "result.json").write_text(json.dumps(J, indent=1))


if __name__ == "__main__": c, *a = ARG; dict(real=real, few=few, learn=learn, repeat=repeat, eval=evaluate, table=table, all=lambda w="1": everything(int(w)))[c](*a)
