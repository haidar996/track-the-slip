"""Rehearsal of the locked test (real_test.py) with the OLD matches only.  It needs no internet and writes only into the folder that is given.
  python3 -W ignore -B real_test_rehearsal.py known FOLDER                    the test program must repeat the known result of the 90 learning hits (leave one match out), and the learning error of the numbers to lock
  python3 -W ignore -B real_test_rehearsal.py path  FOLDER RAW_LOG.gz         whole way of a new match: download from a local web server that breaks the line, reading, fits, evaluation; damaged file; error page
  python3 -W ignore -B real_test_rehearsal.py fits  FOLDER [PART OF]          the fits of the old matches, made again, must be the same
  python3 -W ignore -B real_test_rehearsal.py rules FOLDER                    stop rule, decision rule, lock
  python3 -W ignore -B real_test_rehearsal.py power FOLDER [DRAWS d|d5 LEVEL] how likely is it that 20 new matches confirm the claim?"""
import sys, json, time, glob, os, threading, http.server, urllib.parse, resource, subprocess, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import real_test as T
from real_data import load_hits
from real_learn import folds, interval, OUT


def old_errors(H):
    """Every match is forecast with the numbers that were learned without it, but with the functions of the test program."""
    E, P = {}, {}
    for i, te in folds(H).items():
        if i == "all": continue
        M = {f: min((json.loads(((T.OLD / "learned_imm" if f.startswith("imm") else OUT) / f"{f}_fold{i}_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_error"]) for f in ("roll", "roll+mu", "slip", "slip+mu", "imm", "imm+mu")}; assert all(r["left_out"] == te.tolist() for r in M.values())
        e, p, bad = T.errors([H[k] for k in te], {f: dict(engine="immkf" if f.startswith("imm") else "slipkf", slip=f.startswith("slip"), numbers=r["numbers"]) for f, r in M.items()} | {k: v for k, v in T.numbers().items() if "simulator" in k}); assert not sum(bad.values())
        for f in e: E.setdefault(f, np.full((len(H), 3), np.nan))[te] = e[f]; P.setdefault(f, np.full((len(H), 3), np.nan))[te] = p[f]
    return E, P


def known(folder):
    H = load_hits(); m, sp = np.array([h["match"] for h in H]), np.array([h["speed"] for h in H]); E, P = old_errors(H); W = T.law_errors(T.OLD, H); z = np.load(OUT / "result.npz")
    S = [(x, z[f"{t}|{f}"]) for t, Q in (("E", E), ("P", P)) for f, x in Q.items() if f"{t}|{f}" in z.files]; print(f"our filters ({len(S)} tables): largest difference to the stored result (mm):", max(np.nanmax(np.abs(a - b)) for a, b in S), "  not finite at the same places:", all((np.isfinite(a) == np.isfinite(b)).all() for a, b in S))
    best = min(("imm", "imm+mu"), key=lambda f: E[f][:, 1].mean()); print("opponent in test 5 by the rule (IMM variant with the smaller error on the old matches):", best); assert best == T.RIVAL
    R = T.judge(E, P, W, m, sp); d = E["slip+mu"][:, 1] - E["roll+mu"][:, 1]; print("interval as in real_learn.py:", np.allclose(interval(d, m), [R["primary"]["low"], R["primary"]["high"]], atol=1e-12)); T.show(R); M = T.numbers(); e, _, _ = T.errors(H, M)
    print("\nnumbers to lock: error on all 90 hits (mm) and learning error stored with them:", {f: (round(e[f][:, 1].mean(), 6), round(min(M[f]["learning_error_mm"]), 6)) for f in ("roll", "roll+mu", "slip", "slip+mu", "imm", "imm+mu")}); np.savez(folder / "known.npz", d=d, m=m, d5=E["slip+mu"][:, 1] - E[T.RIVAL][:, 1]); print(f"largest difference to the online filters with the numbers to lock: {T.online(H, M, e):.1e} mm")


class Line(http.server.BaseHTTPRequestHandler):
    """Local web server.  It breaks the line after `cut` bytes and goes on where it is asked to (Range), or cannot go on in the middle (ranges=False)."""
    files, cut, ranges, asked = {}, 1 << 40, True, []

    def do_GET(self):
        name = urllib.parse.unquote(self.path.strip("/")); f = self.files[name]; size = os.path.getsize(f); r = self.headers.get("Range") if self.ranges else None; a = int(r[6:].split("-")[0]) if r else 0; self.asked.append((name, a)); self.send_response(206 if r else 200); self.send_header("Content-Length", str(size - a))
        if r: self.send_header("Content-Range", f"bytes {a}-{size - 1}/{size}")
        self.end_headers(); left = min(self.cut, size - a)
        try:
            with open(f, "rb") as g:
                g.seek(a)
                while left > 0 and (b := g.read(min(left, 1 << 20))): self.wfile.write(b); left -= len(b)
        except (BrokenPipeError, ConnectionResetError): pass                                                               # the other side hung up
        self.close_connection = True

    def log_message(self, *a): pass


def path(folder, raw):
    size = os.path.getsize(raw); web, new = folder / "web", folder / "new"; web.mkdir(parents=True, exist_ok=True); shutil.rmtree(new, ignore_errors=True); T.PAUSE = 0.3; good, bad = "2026-07-02_09-16_GROUP_PHASE_TIGERs_Mannheim-vs-Ri-one.log.gz", "2026-07-02_09-17_DAMAGED_File-vs-File.log.gz"
    with open(raw, "rb") as f: (web / "bad").write_bytes(f.read(20_000_000))
    (web / "page").write_text("<html>not found</html>" * 100); Line.files, Line.cut = {good: raw, bad: web / "bad", "page": web / "page"}, 70_000_000; S = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Line); threading.Thread(target=S.serve_forever, daemon=True).start(); url = lambda p: f"http://127.0.0.1:{S.server_port}/{urllib.parse.quote(p)}"
    page = []; t = threading.Thread(target=lambda: page.append(T.fetch(url("page"), folder / "page.part", 1 << 30, time.time() + 600))); t.start(); P = [(f"/logs/{good}", size), (f"/logs/{bad}", 20_000_000)]; U = lambda p: url(p.split("/")[-1])
    print("first start, time limit 0 minutes ->", T.read(U, 0, P, new)); print("second start ->", repr(T.read(U, 30, P, new))); print("places where the download went on (MB):", [(n[11:17], round(a / 1e6)) for n, a in Line.asked if n != "page"]); print("state:", {k: (x["state"], x["tries"], x["arrivals"], x["useful"]) for k, x in T.state(new).items()}, "  raw files left:", os.listdir(new / "raw"), f"  largest memory of one process: {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6:.2f} GB")
    Line.cut, Line.ranges, x = 1 << 40, False, folder / "again.part"; x.write_bytes(open(raw, "rb").read(5_000_000)); print("server that cannot go on in the middle ->", repr(T.fetch(url(good), x, size, time.time() + 600)), " same file:", T.digest(x) == T.digest(raw)); x.unlink(); t.join(); print("error page instead of a log ->", page); S.shutdown()
    print("\nThe filters have never seen this match (it was used only to develop the reading and the motion law):"); T.evaluate(new, T.numbers(), P)
    try: T.evaluate(new, T.numbers(), P)
    except AssertionError as e: print("second evaluation ->", e)
    try: T.evaluate(folder / "empty", T.numbers(), P)
    except AssertionError as e: print("evaluation before reading is finished ->", e)


def fits(folder, part=0, of=1):
    (folder / "fits").mkdir(parents=True, exist_ok=True); worst = 0.0
    for f in sorted(glob.glob(str(T.OLD / "2026-*.npz")), key=os.path.getsize)[int(part)::int(of)]:
        g = folder / "fits" / os.path.basename(f); subprocess.run([sys.executable, "-I", "-B", str(T.HERE / "all_hits.py"), str(g), f], check=True, stdout=subprocess.DEVNULL); a, b = np.load(g)["M"], np.load(T.OLD / "fits" / os.path.basename(f))["M"]; assert a.shape == b.shape and (np.isfinite(a) == np.isfinite(b)).all(); worst = max(worst, np.nanmax(np.abs(a - b)) if a.size else 0.0)
    print(f"part {part}: fits made again, largest difference of any number: {worst}")


def rules(folder):
    P = T.order(); S, seen = {}, []; print(f"{len(P)} matches in the order after the 9 learning matches; the first 20: {sum(s for _, s in P[:20]) / 1e9:.2f} GB; none of them is there already: {not any((T.OLD / (T.key(p) + '.npz')).exists() for p, _ in P)}")
    for per in (10, 3, 0):                                                                                        # useful hits per match
        S = {}
        while (i := T.wanted(S, P)) is not None: S[T.key(P[i][0])] = dict(state="done", useful=per)
        print(f"   {per} useful hits per match -> {len(S)} matches are read, {per * len(S)} hits")
    S = {T.key(P[0][0]): dict(state="damaged once", useful=0)}; print("   a file that failed once is asked for again:", T.wanted(S, P) == 0, "  a match that is being read is not asked for twice:", T.wanted({}, P, {T.key(P[0][0])}) == 1)
    H = load_hits(); m, sp = np.array([h["match"] for h in H]), np.array([h["speed"] for h in H]); E, Q = old_errors(H); W = T.law_errors(T.OLD, H); w = lambda E, Q, W: (lambda R: [R["primary"]["confirmed"], *(x["confirmed"] for x in R["secondary"].values())])(T.judge(E, Q, W, m, sp)); other = {"slip+mu": "roll+mu", "roll+mu": "slip+mu", "slip": "roll", "roll": "slip", T.RIVAL: "slip+mu"}
    print("primary and 5 secondary tests confirmed: known result", w(E, Q, W)); print("   the names of the filters and laws exchanged     ", w({f: E[other.get(f, f)] for f in E}, {f: Q[other.get(f, f)] for f in Q}, W[:, ::-1])); rng = np.random.default_rng(1); n = {f: x + (0 if f.startswith("roll") else rng.normal(0, 5, x.shape)) for f, x in E.items()}; print("   the slip filter only noisier, not better         ", w({f: n["roll+mu" if f in ("slip+mu", T.RIVAL) else "roll" if f == "slip" else f] + (rng.normal(0, 5, x.shape) if "slip" in f else 0) for f, x in E.items()}, Q | {"slip+mu": Q["roll+mu"] + rng.normal(0, 5, Q["roll+mu"].shape)}, W[:, :1] + rng.normal(0, .1, W.shape)))
    print("duplicates: all learning hits given as new ones ->", int(T.once(H, H).sum()), "stay; the same list twice ->", int(T.once(H + H, []).sum()), "stay")
    if T.SUMS.exists():
        print("lock: changed or missing now:", T.changed() or "none"); keep = T.SUMS; T.SUMS = folder / "sums.txt"; T.SUMS.write_text(keep.read_text().replace(T.digest(T.ROOT / "slipkf.py"), "0" * 64).replace("numpy ", "numpy 0.")); print("   with a wrong checksum and another package version:", T.changed()); T.SUMS = keep


def power(folder, draws=1000, which="d", level=0.05):
    z = np.load(folder / "known.npz"); d, m = z[which], z["m"]; level = float(level); print("against the rolling filter" if which == "d" else "against the IMM", f"(level {level})"); U = [d[m == x] for x in sorted(set(m))]; big = max(range(len(U)), key=lambda i: len(U[i])); rng = np.random.default_rng(0); real = d.mean(); print(f"{len(d)} old hits: {real:+.1f} mm; without the match with {len(U[big])} hits: {np.concatenate([u for i, u in enumerate(U) if i != big]).mean():+.1f} mm")
    def share(pool, shift, n, flip=False):
        ok, hits = 0, []
        for _ in range(int(draws)):
            q = [(u + shift) * (rng.choice([-1, 1]) if flip else 1) for i in rng.integers(0, len(pool), n) for u in [pool[i]]]; x = np.concatenate(q); g = np.repeat(np.arange(n), [len(u) for u in q]); r = T.compare(x, np.zeros(len(x)), g); ok += r["p"] < level and r["high"] < 0; hits.append(len(x))
        return ok / int(draws), int(np.median(hits))
    A = [*U, np.zeros(0)]; B = [u for i, u in enumerate(U) if i != big] + [np.zeros(0)]                                    # one of the nine matches had no hit
    for name, pool, s in (("as large as in the old matches", A, 1.0), ("2/3 as large", A, 2 / 3), ("half as large", A, 0.5), ("1/3 as large", A, 1 / 3), ("no difference (false alarm)", A, 0.0)): p, n = share(pool, (1 - s) * -real, 20); print(f"   20 new matches (about {n} hits), true difference {name}: confirmed in {100 * p:.1f} %", flush=True)
    p, n = share(B, 0.0, 20); print(f"   20 new matches (about {n} hits) like the old ones without the big one: confirmed in {100 * p:.1f} %"); p, n = share(A, 0.0, 10); print(f"   10 new matches (about {n} hits), as large as in the old matches: confirmed in {100 * p:.1f} %"); p, n = share(A, 0.0, 20, True); print(f"   no difference, sign of every match by chance (false alarm): confirmed in {100 * p:.1f} %")


if __name__ == "__main__": f = Path(sys.argv[2]); f.mkdir(parents=True, exist_ok=True); globals()[sys.argv[1]](f, *sys.argv[3:])
