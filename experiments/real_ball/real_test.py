"""LOCKED TEST on new matches: does the slip filter forecast real balls better, too?   All rules: docs/real_ball_test_design.md and docs/real_ball_test_amendment_1.md (the IMM as a second opponent)
  python3 -W ignore -B real_test.py lock                       once: learned numbers -> locked_numbers.json, checksums -> docs/real_ball_test_files.txt
  python3 -I -B        real_test.py verify                     did a file change since then?
  python3 -I -B        real_test.py read TOKEN_FILE MINUTES    download, wall hits and motion-law fits of the test matches; shows only counts; can be stopped and started again
  python3 -I -B        real_test.py state                      which matches are read, how many useful hits
  python3 -W ignore -B real_test.py evaluate                   ONCE, when reading is finished
Which matches, how many, and when to stop is fixed here, so nobody can choose after a result was seen.  Rehearsal on the old matches: real_test_rehearsal.py"""
import sys, os, json, time, hashlib, platform, shutil, subprocess, urllib.parse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), "/home/haidar/.local/lib/python3.10/site-packages"]
import numpy as np
NEW, OLD, SUMS, LOCKED = ROOT / "outputs" / "real_ball_test", ROOT / "outputs" / "real_ball", ROOT / "docs" / "real_ball_test_files.txt", HERE / "locked_numbers.json"
LEARNED, MUST, ENOUGH, PAUSE = 9, 20, 100, 5                                # numbers 1 to 9 of the random order: learning.  Test = the next 20.  Fewer than 100 useful hits: go on in the same order, one match at a time
RIVAL = "imm"                                                     # opponent in secondary test 5: the IMM variant with the smaller error on the old matches (rule written down before the IMM learned)
HS, PARTS = (0.2, 0.5, 1.0), {"hit comes later": (-1.0, -0.5), "over the hit": (-0.5, 0.0), "after the hit": (0.0, 1.0)}          # seconds ahead; when the forecast was made (0 = the hit)
FILES = [*("experiments/real_ball/" + n for n in ("extract_ssl.py", "wall_hits.py", "read_matches.py", "all_hits.py", "law.c", "real_data.py", "real_learn.py", "real_learn_imm.py", "real_test.py", "robocup2026_files.json", "locked_numbers.json")), "docs/real_ball_test_design.md", "docs/real_ball_test_amendment_1.md", "experiments/step_11a_learn_opponents.py",
         "experiments/step_10b_learn.py", "slipkf.py", "slipkf_core.cpp", "immkf.py", "immkf_core.cpp", "outputs/build/slipkf_core_*.so", "outputs/build/immkf_core_*.so", "outputs/real_ball/law.so", "outputs/real_ball/2026-*.npz", "outputs/real_ball/fits/2026-*.npz", "outputs/real_ball/learned_v2/*", "outputs/real_ball/learned_imm/*"]


# ---------------------------------------------------------------- the lock
def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20): h.update(b)
    return h.hexdigest()


def versions(): import scipy; return f"# python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}"


def changed():
    """Everything that is not as it was when the test was locked.  Empty = all right."""
    L = SUMS.read_text().splitlines(); bad = [] if L[0] == versions() else [f"{L[0]} -> {versions()}"]; return bad + [n for h, n in (l.split("  ", 1) for l in L[1:]) if not (ROOT / n).exists() or digest(ROOT / n) != h]


def numbers():
    """The numbers of the test: learned on all 90 hits; of the three starts the one with the smallest learning error counts, as in the main test."""
    M = {}; best = lambda name: (lambda R: (R, min(R, key=lambda r: r["train_error"])))([json.loads((ROOT / name.format(j)).read_text()) for j in range(3)])
    def add(name, files, engine, slip, on, n=None): R, b = best(files); assert n is None or all(r["n_train"] == n and not r["left_out"] for r in R); M[name] = dict(engine=engine, slip=slip, learned_on=on, start=b["start"], learning_error_mm=[1000 * r["train_error"] for r in R], numbers=b["numbers"])
    for f in ("roll", "roll+mu", "slip", "slip+mu", "imm", "imm+mu"): i = f.startswith("imm"); add(f, f"outputs/real_ball/learned_{'imm' if i else 'v2'}/{f}_foldall_s{{}}.json", "immkf" if i else "slipkf", f.startswith("slip"), "the 90 real hits of matches 1 to 9", 90)
    for f in ("roll+mu", "slip+mu", "imm+mu"): i = f.startswith("imm"); add(f + " (simulator B)", f"outputs/step3{'_opponents' if i else ''}/B_all_real/{f}_s{{}}.json", "immkf" if i else "slipkf", f.startswith("slip"), "350 launches of simulator B, camera all_real")
    return M


def lock():
    assert not SUMS.exists() and not NEW.exists(), "the test is already locked, or new matches are already there"
    LOCKED.write_text(json.dumps(numbers(), indent=1) + "\n"); F = [sorted(p for p in ROOT.glob(g) if p.is_file()) for g in FILES]; assert all(F); F = [p for x in F for p in x]; SUMS.write_text(versions() + "\n" + "".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in F)); print(f"locked: {len(F)} files, {versions()[2:]}")


# ---------------------------------------------------------------- reading
def order(): from read_matches import choose; return choose(HERE / "robocup2026_files.json", 10 ** 6)[LEARNED:]


def key(p): return p.split("/")[-1].replace(".log.gz", "").replace("ô", "o")


def final(x): return x.get("state") in ("done", "damaged")


def state(folder): f = folder / "reading.json"; return json.loads(f.read_text()) if f.exists() else {}


def wanted(S, P, busy=()):
    """The next match that the rule asks for.  None = reading is finished."""
    for i, (p, _) in enumerate(P):
        if i >= MUST and sum(x.get("useful", 0) for x in S.values()) >= ENOUGH: return None
        if key(p) not in busy and not final(S.get(key(p), {})): return i


def one(raw, name, folder):
    """Its own process for every match: log -> arrivals at a wall -> useful hits and motion-law fits (the programs of the learning matches, unchanged).  Shows only counts, no errors."""
    from read_matches import process
    folder, k = Path(folder), key(name); r = dict(state="damaged", number=0, bytes=os.path.getsize(raw), sha256=digest(raw), arrivals=0, useful=0, read=time.strftime("%F %T")); dst, fit = folder / f"{k}.npz", folder / "fits" / f"{k}.npz"
    try:
        with open(raw, "rb") as f: ok = process(f, name, str(dst) + ".part.npz")
    except (EOFError, OSError, AssertionError, ValueError) as e: ok = False; print(f"{k}: {type(e).__name__} {str(e)[:120]}")
    if ok:
        os.rename(str(dst) + ".part.npz", dst); subprocess.run([sys.executable, "-I", "-B", str(HERE / "all_hits.py"), str(fit) + ".part.npz", str(dst)], check=True, stdout=subprocess.DEVNULL); os.rename(str(fit) + ".part.npz", fit)
        z = np.load(fit); c = {n: i for i, n in enumerate(z["keys"])}; M = z["M"]; r.update(state="done", arrivals=len(np.unique(M[:, c["event"]])), useful=len(np.unique(M[M[:, c["useful"]] == 1, c["event"]])))
    elif os.path.exists(str(dst) + ".part.npz"): os.remove(str(dst) + ".part.npz")
    print(json.dumps(r))


def fetch(url, part, size, until):
    """Download one file.  A line that breaks costs nothing: the next try goes on where the last one stopped.  Returns "" when the file is complete, else the reason.  At most 5 tries without progress."""
    def here():                                                                                                                      # bytes that are here.  Something that is not a packed log (an error page) or is too long is thrown away
        n = part.stat().st_size if part.exists() else 0
        if n and (n > size or open(part, "rb").read(2) != b"\x1f\x8b"): part.unlink(); n = 0
        return n
    idle, have = 0, here()
    while have < size:
        if time.time() > until: return "time limit"
        if idle >= 5: return "no connection"
        time.sleep(PAUSE * idle); code = subprocess.run(["curl", "-sfL", "-A", "research-script/1.0", "--connect-timeout", "30", "--speed-limit", "2000", "--speed-time", "60", "--max-time", str(max(5, int(until - time.time()))), "-C", "-", "-o", str(part), url]).returncode
        if code == 33: part.unlink(missing_ok=True)                                                                                  # the server cannot go on in the middle: start again
        now = here(); idle = 0 if now > have else idle + 1; have = now
    return ""


def read(url, minutes, P=None, folder=NEW):
    P, S, until, busy, stop = P or order(), state(folder), time.time() + 60 * minutes, {}, ""; [(folder / x).mkdir(parents=True, exist_ok=True) for x in ("raw", "fits")]; t0, raw = time.time(), lambda k: folder / "raw" / f"{k}.log.gz"

    def work(p):
        c = subprocess.run([sys.executable, "-I", "-B", __file__, "one", str(raw(key(p))), p.split("/")[-1].replace(".log.gz", ""), str(folder)], capture_output=True, text=True, env=os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}); assert c.returncode == 0, c.stderr[-1500:]; return c.stdout.strip().splitlines()

    def collect():
        if busy: wait(list(busy.values()), return_when=FIRST_COMPLETED)
        for k in [k for k, j in busy.items() if j.done()]:
            *text, last = busy.pop(k).result(); r, was = json.loads(last), S.get(k, {}); r.update(tries=was.get("tries", 0) + 1, number=LEARNED + 1 + [key(p) for p, _ in P].index(k))
            if r["state"] == "damaged" and was.get("sha256") != r["sha256"] and r["tries"] < 3: r["state"] = "damaged once"                # it counts as damaged only when a second download gives the same file
            S[k] = r; tmp = folder / "reading.tmp"; tmp.write_text(json.dumps(S, indent=1)); tmp.rename(folder / "reading.json"); raw(k).unlink(missing_ok=True)
            print("\n".join(text)); print(f"   number {r['number']}: {r['state']}, {r['useful']} useful hits.  Together {sum(final(x) for x in S.values())} matches, {sum(x['useful'] for x in S.values())} useful hits, {(time.time() - t0) / 60:.1f} min", flush=True)

    with ThreadPoolExecutor(2) as pool:
        while not stop:
            i = wanted(S, P, busy)
            if busy and (i is None or i >= MUST or len(busy) >= 3): collect(); continue
            if i is None: break
            p, size = P[i]; k = key(p); have = raw(k).stat().st_size if raw(k).exists() else 0
            if shutil.disk_usage(folder).free - (size - have) < 0.8e9:
                if busy: collect(); continue
                stop = "not enough space on the disk"; break
            if time.time() > until: stop = "time limit"; break
            if open("/sys/class/power_supply/AC/online").read().strip() != "1" and int(open("/sys/class/power_supply/BAT0/capacity").read()) < 30: stop = "battery"; break
            stop = fetch(url(p), raw(k), size, until)
            if not stop: busy[k] = pool.submit(work, p)
        while busy: collect()
    print(f"END: {stop or 'reading is finished'}; {sum(final(x) for x in S.values())} matches, {sum(x['useful'] for x in S.values())} useful hits, {(time.time() - t0) / 60:.1f} min", flush=True); return stop


# ---------------------------------------------------------------- the evaluation
def errors(H, methods):
    """One error per hit (mm): RMS of the forecast error over the scored pictures.  E: 0.2 / 0.5 / 1.0 s ahead, P: 0.5 s ahead by the time of the forecast.  No number where a forecast is scored = 1000 mm."""
    from real_data import build, straight, GEO
    import importlib; D = [build(H, HS)[0]] + [build(H, (0.5,), v)[0] for v in PARTS.values()]; E, P, bad = {}, {}, {}
    for name, m in methods.items():
        x = [1000 * importlib.import_module(m["engine"]).launch_rms(m["numbers"], d, GEO, m["slip"], threads=1) for d in D]; w = [(d["count"] > 0) & ~np.isfinite(y) for d, y in zip(D, x)]; x = [np.where(a, 1000.0, y) for a, y in zip(w, x)]; E[name], P[name], bad[name] = x[0], np.concatenate(x[1:], 1), int(sum(a.sum() for a in w))
    E["straight on"], P["straight on"] = 1000 * straight(H, HS), 1000 * np.stack([straight(H, (0.5,), v)[:, 0] for v in PARTS.values()], 1); return E, P, bad


def compare(a, b, m):
    """a minus b, one error per hit (mm).  One-sided Wilcoxon test (a smaller) over the hits; 95 % interval from a bootstrap over whole MATCHES, because hits of one match are not independent."""
    from scipy.stats import wilcoxon
    o = np.isfinite(a) & np.isfinite(b); d, q = (a - b)[o], m[o]; u = sorted(set(q)); S, N = np.array([d[q == x].sum() for x in u]), np.array([(q == x).sum() for x in u]); i = np.random.default_rng(0).integers(0, len(u), (20000, len(u))); lo, hi = np.percentile(S[i].sum(1) / N[i].sum(1), [2.5, 97.5])
    return dict(hits=len(d), a=a[o].mean(), b=b[o].mean(), difference=d.mean(), low=lo, high=hi, p=wilcoxon(d, alternative="less").pvalue, hits_better=int((d < 0).sum()), matches=len(u), matches_better=int((S < 0).sum()), by_match={x: [int(n), s / n] for x, n, s in zip(u, N, S)})


def law_errors(folder, H):
    """Error (mm) of both motion laws on unseen pictures, for the same hits and the same camera view as the filters."""
    out = []
    for h in H:
        z = np.load(next((folder / "fits").glob(f"*{h['match']}.npz"))); c = {n: i for i, n in enumerate(z["keys"])}; M = z["M"]; v = M[(M[:, c["useful"]] == 1) & (M[:, c["event"]] == h["event"])]; seen = np.round(v[:, c["seen_before"]] + v[:, c["seen_after"]], 3); out.append(v[np.lexsort((v[:, c["cam"]], -seen))[0]][[c["e1"], c["e2"]]])
    return np.array(out)


def once(H, old):
    """A hit counts only once, and no hit of the learning matches may be in the test (a match could be stored under two names)."""
    name = lambda h: tuple(np.round(h["xd"][h["td"] > 0][:6].ravel(), 5)); seen, ok = {name(h) for h in old}, []
    for h in H: ok.append(name(h) not in seen); seen.add(name(h))
    return np.array(ok)


def online(H, methods, E):
    """Largest difference (mm) between the errors above and those of the online filter, which gets one picture after the other like a robot would."""
    import slipkf as K, immkf as I; from real_data import build, L; D = build(H, HS)[0]; ok, tg, worst = D["ok"].reshape(-1, 3), D["tg"].reshape(-1, 3, 2), 0.0
    for name, m in methods.items():
        for i, h in enumerate(H):
            f, e = I.IMMKF(m["numbers"], L=L, obs=None) if m["engine"] == "immkf" else K.SlipKF(m["numbers"], m["slip"], L=L, obs=None), [[] for _ in HS]; a = D["off"][i] // K.EVERY
            for k in range(K.EVERY * D["nb"][i]):
                if k < len(h["t"]): f.update(h["t"][k], h["Z"][k] if h["use"][k] else None, bool(h["use"][k]))
                if k % K.EVERY == 0: [e[j].append(((np.array(f.forecast(HS[j])[:2]) - tg[a + k // K.EVERY, j]) ** 2).sum()) for j in np.flatnonzero(ok[a + k // K.EVERY])]
            for j, x in enumerate(e): worst = max(worst, abs(1000 * np.sqrt(np.mean(x)) - E[name][i, j])) if x else worst
    return worst


def judge(E, P, W, m, sp):
    """All tests.  Better = one-sided p < 0.05 AND the whole 95 % interval below zero.  The 5 secondary tests share one Holm correction."""
    R = dict(primary=compare(E["slip+mu"][:, 1], E["roll+mu"][:, 1], m), secondary={"1  0.2 s ahead: slip+mu against roll+mu": compare(E["slip+mu"][:, 0], E["roll+mu"][:, 0], m), "2  0.5 s ahead, without adaptive friction: slip against roll": compare(E["slip"][:, 1], E["roll"][:, 1], m),
             "3  0.5 s ahead, forecasts made after the hit: slip+mu against roll+mu": compare(P["slip+mu"][:, 2], P["roll+mu"][:, 2], m), "4  motion law on unseen pictures: slides then rolls against rolls at once": compare(W[:, 1], W[:, 0], m),
             f"5  0.5 s ahead: slip+mu against the IMM ({RIVAL})": compare(E["slip+mu"][:, 1], E[RIVAL][:, 1], m)})
    p = [x["p"] for x in R["secondary"].values()]; o = np.argsort(p); h = np.empty(len(p)); h[o] = np.minimum(1, np.maximum.accumulate([(len(p) - i) * p[j] for i, j in enumerate(o)]))
    R["primary"]["confirmed"] = bool(R["primary"]["p"] < 0.05 and R["primary"]["high"] < 0)
    for x, q in zip(R["secondary"].values(), h): x.update(holm=q, confirmed=bool(q < 0.05 and x["high"] < 0))
    big = max(set(m), key=lambda x: (m == x).sum()); s = m != big; R["also"] = {f"{s} s ahead: {a} against {b}": compare(E[a][:, j], E[b][:, j], m) for a, b in (("slip+mu", "roll+mu"), ("slip", "roll"), ("roll+mu", "roll"), ("slip+mu", "slip"), ("slip+mu", "imm+mu"), ("slip+mu", "imm"), ("imm+mu", "roll+mu"), ("imm+mu", "imm"), ("slip+mu (simulator B)", "roll+mu (simulator B)")) for j, s in enumerate(HS)}
    R["also"] |= {f"0.5 s ahead, {k}: slip+mu against {b}": compare(P["slip+mu"][:, j], P[b][:, j], m) for b in ("roll+mu", RIVAL) for j, k in enumerate(PARTS)} | {f"0.5 s ahead, {a} to {b} m/s: slip+mu against roll+mu": compare(E["slip+mu"][q, 1], E["roll+mu"][q, 1], m[q]) for a, b in ((0.6, 1.0), (1.0, 1.7), (1.7, 9.0)) for q in [(sp >= a) & (sp < b)] if q.sum() > 5}
    if s.any(): R["also"] |= {f"0.5 s ahead, without the match with the most hits: slip+mu against {b}": compare(E["slip+mu"][s, 1], E[b][s, 1], m[s]) for b in ("roll+mu", RIVAL)}
    R["means"] = {f: [*np.nanmean(E[f], 0), *np.nanmean(P[f], 0)] for f in E}; R["law_median"] = np.median(W, 0).tolist(); R["hits"], R["matches"] = len(m), len(set(m)); return R


def show(R):
    line = lambda x: f"{x['b']:6.1f} -> {x['a']:6.1f} mm, {x['difference']:+6.1f} [{x['low']:+.1f}, {x['high']:+.1f}] ({100 * x['difference'] / x['b']:+.0f} %), p = {x['p']:.1e}, better in {x['hits_better']} of {x['hits']} hits and {x['matches_better']} of {x['matches']} matches"
    print(f"{R['hits']} hits in {R['matches']} matches.  Mean error (mm){'':12s}0.2 s   0.5 s   1.0 s   | 0.5 s ahead:  " + "   ".join(PARTS)); [print(f"   {f:32s}", "  ".join(f"{v:6.1f}" for v in x[:3]), "  | ", "         ".join(f"{v:6.1f}" for v in x[3:])) for f, x in R["means"].items()]
    print(f"\nPRIMARY TEST, 0.5 s ahead, slip+mu against roll+mu: {'CONFIRMED' if R['primary']['confirmed'] else 'NOT CONFIRMED'}\n   {line(R['primary'])}\n   by match:", "  ".join(f"{n} hits {d:+.1f}" for n, d in R["primary"]["by_match"].values()))
    print("\nSECONDARY TESTS (Holm)"); [print(f"   {k}: {'confirmed' if x['confirmed'] else 'NOT confirmed'} (corrected p = {x['holm']:.1e})\n      {line(x)}") for k, x in R["secondary"].items()]; print(f"      motion law, median error: {R['law_median'][0]:.2f} -> {R['law_median'][1]:.2f} mm")
    print("\nALSO REPORTED (no test, only for information)"); [print(f"   {k}: {line(x)}") for k, x in R["also"].items()]


def evaluate(folder=NEW, methods=None, P=None):
    from real_data import load_hits
    methods, S = methods or json.loads(LOCKED.read_text()), state(folder); assert wanted(S, P or order()) is None, "reading is not finished"; assert not (folder / "result.json").exists(), "the test was already evaluated, and this is done only once"
    A = load_hits(folder); ok = once(A, load_hits(OLD) if folder != OLD else []); H = [h for h, x in zip(A, ok) if x]; m, sp = np.array([h["match"] for h in H]), np.array([h["speed"] for h in H]); E, Q, bad = errors(H, methods); W = law_errors(folder, H); R = judge(E, Q, W, m, sp); damaged = [x["number"] for x in S.values() if x["state"] == "damaged"]
    R.update(evaluated=time.strftime("%F %T"), read=len(S), damaged=damaged, arrivals=sum(x["arrivals"] for x in S.values()), double=int((~ok).sum()), no_number=bad, hits_without_forecast=[int((~np.isfinite(E["roll+mu"][:, j])).sum()) for j in range(3)], speed=np.percentile(sp, [0, 25, 50, 75, 100]).tolist(), irregular_clock=sum(not h["regular"] for h in H))
    (folder / "result.json").write_text(json.dumps(R, indent=1)); np.savez(folder / "result.npz", match=m, speed=sp, event=np.array([h["event"] for h in H]), law=W, **{"E|" + f: x for f, x in E.items()}, **{"P|" + f: x for f, x in Q.items()})
    print(f"evaluated {R['evaluated']}; {R['read']} matches read, damaged: {damaged or 'none'}; {R['arrivals']} balls arrived at a wall; hits left out because they are there twice: {R['double']}; errors that are not numbers: {sum(bad.values())}; hits without a scored forecast 0.2 / 0.5 / 1.0 s ahead: {R['hits_without_forecast']}")
    print("speed towards the wall (m/s), smallest / 25 % / median / 75 % / largest:", np.round(R["speed"], 2), "\n"); show(R); print(f"\ncheck: largest difference to the online filter: {online(H, {f: methods[f] for f in ('roll+mu', 'slip+mu', RIVAL)}, E):.1e} mm"); return R


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "lock": lock()
    elif a[0] == "one": one(*a[1:4])
    else:
        B = changed(); print(f"{len(SUMS.read_text().splitlines()) - 1} locked files checked, changed or missing: {B or 'none'}", flush=True)
        if B: sys.exit("stopped: something changed after the lock")
        if a[0] == "read": t = Path(a[1]).read_text().strip(); read(lambda p: f"https://seafile.tigers-mannheim.de/d/{t}/files/?" + urllib.parse.urlencode({"p": p, "dl": 1}), float(a[2]))
        elif a[0] == "state": S, P = state(NEW), order(); [print(f"   {x['number']:3d}  {x['state']:12s} {x['arrivals']:4d} arrivals {x['useful']:4d} useful  {k}") for k, x in sorted(S.items(), key=lambda y: y[1]["number"])]; i = wanted(S, P); print(f"{sum(final(x) for x in S.values())} matches, {sum(x['useful'] for x in S.values())} useful hits;", "reading is finished" if i is None else f"next: number {LEARNED + 1 + i}, {P[i][1] / 1e6:.0f} MB")
        elif a[0] == "evaluate": evaluate()
