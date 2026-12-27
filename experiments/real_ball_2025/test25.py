"""LOCKED TEST on another event (RoboCup 2025): another floor, another hall, another year.   Rules: docs/real_ball_2025_design.md
  python3 -W ignore -B test25.py lock                       once: checksums -> docs/real_ball_2025_files.txt
  python3 -W ignore -B test25.py verify                     did a file change since then?
  python3 -W ignore -B test25.py read TOKEN_FILE MINUTES    download, wall hits; shows only counts; can be stopped and started again
  python3 -W ignore -B test25.py state
  python3 -W ignore -B test25.py learn                      the four filters learn on the learning matches of 2025, and once on the old hits of 2026; finished files are skipped
  python3 -W ignore -B test25.py evaluate                   ONCE, when reading and learning are finished
Reading, choice of the hits and statistics are the unchanged programs of the first real-ball test (../real_ball); the filters are those of ../limits_2026-12-25/xkf with the additions switched on or off."""
import sys, os, json, time, urllib.parse; sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, str(ROOT / "experiments/limits_2026-12-25/xkf"))
import learn as X, clean as CL, real_data as RD, real_test as T
import ast, numpy as np
K, S10 = X.K, X.S10; assert "xkf" in K.__file__
NEW, SUMS, EVENTS = ROOT / "outputs/real_ball_2025", ROOT / "docs/real_ball_2025_files.txt", ROOT / "experiments/limits_2026-12-25/events.json"
SEED, LARGEST, STEP0, LEARN, MUST, ENOUGH, HS = 20261226, 400e6, "2025-07-16_20-12_FRIENDLY_Delft_Mercurians-vs-RoboDragons", 40, 20, 100, (0.2, 0.5, 1.0)
V = {"rolling": ("roll", False), "ours": ("none", False), "rolling + hop": ("roll+hop", True), "extended": ("hop+bank+freeze", True)}                    # name -> additions, learns also on free balls that still slide
FILES = ["experiments/real_ball_2025/*.py", "docs/real_ball_2025_design.md", "experiments/limits_2026-12-25/events.json", "experiments/limits_2026-12-25/xkf/*.py", "experiments/limits_2026-12-25/xkf/*.cpp", "outputs/limits/build/*", "outputs/limits/xkf/clean.npz", "outputs/limits/slide_old/errors.npz", "outputs/limits/slide_old/fits/*",
         *(f for f in T.FILES if not f.startswith("docs/"))]


# ---------------------------------------------------------------- which matches
def order(): F = [(p, s) for p, s in json.loads(EVENTS.read_text())["2025 robocup"] if s <= LARGEST and STEP0 not in p]; return [F[i] for i in np.random.default_rng(SEED).permutation(len(F))]


def split(S, P):
    """Names of the learning matches (the first of the order until they have LEARN useful hits) and of the test matches (the next MUST, and more, one at a time, until they have ENOUGH useful hits).  A part that is not finished yet is None."""
    n = u = 0; done = lambda i: i < len(P) and T.final(S.get(T.key(P[i][0]), {}))
    while u < LEARN:
        if not done(n): return None, None
        u += S[T.key(P[n][0])].get("useful", 0); n += 1
    k, u = n, 0
    while k - n < MUST or u < ENOUGH:
        if k >= len(P): break                                                                                                        # no more matches: the test is made with those that are there
        if not done(k): return [T.key(p) for p, _ in P[:n]], None
        u += S[T.key(P[k][0])].get("useful", 0); k += 1
    return [T.key(p) for p, _ in P[:n]], [T.key(p) for p, _ in P[n:k]]


def wanted(S, P, busy=()): return None if split(S, P)[1] is not None else next((i for i, (p, _) in enumerate(P) if T.key(p) not in busy and not T.final(S.get(T.key(p), {}))), None)


# ---------------------------------------------------------------- the hits
class names:
    """real_data.load_hits looks for files 2026-*; here only the files of the given matches."""
    def __init__(s, keep): s.keep = keep
    def glob(s, pattern): return [str(Path(pattern).parent / f"{k}.npz") for k in sorted(s.keep) if (Path(pattern).parent / f"{k}.npz").exists()]


def slide_folder(folder, keep, out):
    """The rule of review_2026-12-25/sliding_hits.py: hits that are not useful ONLY because the ball does not roll freely before the wall (no other view of this hit is useful).  Returns their acceleration before the wall (m/s2)."""
    a = {}; (out / "fits").mkdir(parents=True, exist_ok=True)
    for k in keep:
        z = dict(np.load(folder / "fits" / f"{k}.npz")); M, c = z["M"].copy(), {n: i for i, n in enumerate(z["keys"])}
        if len(M):
            g = lambda n: M[:, c[n]]; rest = (np.abs(g("stop")) < 100) & (g("goal") != 1) & (g("seen_before") > .8) & (g("seen_after") > .8) & (g("robot") > 200) & (g("height") < 40) & (g("vn") >= 600); b = g("a_before"); use = {e for e in g("event")[g("useful") == 1]}
            new = rest & ~((b > -1000) & (b < 400)) & np.array([e not in use for e in g("event")]); a |= {(k[8:], int(v[c["event"]])): v[c["a_before"]] / 1000 for v in M[new]}; M[:, c["useful"]] = new
        z["M"] = M; np.savez(out / "fits" / f"{k}.npz", **z); l = out / f"{k}.npz"; l.exists() or l.symlink_to((folder / f"{k}.npz").resolve())
    return a


def offset(folder, keep):
    """How far (mm) before the place that follows from the field size do the balls turn?  Median of the useful hits, as for 2026 (12 mm there)."""
    x = []
    for k in keep: z = np.load(folder / "fits" / f"{k}.npz"); c = {n: i for i, n in enumerate(z["keys"])}; M = z["M"]; x += list(-M[M[:, c["useful"]] == 1, c["stop"]]) if len(M) else []
    return float(np.median(x))


def cams(H, folders, keep):
    """Camera place (x, y, height above the ball; m) for every hit in the coordinates of this hit: the same formulas as learn.cams, for any folders."""
    out = {}
    for folder in folders:
        for f in (Path(p) for p in names(keep).glob(str(folder / "fits" / "*"))):
            F, raw = np.load(f), np.load(folder / f.name); c = {k: i for i, k in enumerate(F["keys"])}; M = F["M"]; info = json.loads(str(raw["info"])); W = RD.walls_of(info); rb = info["ball_radius"] or 21.5; CAM = ast.literal_eval(info["camera_xyz_and_pixels"])
            if len(M) == 0: continue
            U = M[M[:, c["useful"]] == 1]
            for e in np.unique(U[:, c["event"]]):
                v = U[U[:, c["event"]] == e]; seen = np.round(v[:, c["seen_before"]] + v[:, c["seen_after"]], 3); q = v[np.lexsort((v[:, c["cam"]], -seen))[0]]; ax, sg, _, wall = W[int(q[c["wall"]])]; side = (W[2][3] if ax == 0 else W[0][3]) - rb - RD.OFFSET; lh = q[c["along"]]; C = CAM[int(q[c["cam"]])]
                out[f.name[8:-4], int(e)] = (RD.L - (wall - rb - RD.OFFSET - sg * C[ax]) / 1000, RD.L * np.sign(lh) + (C[1 - ax] - np.sign(lh) * side) / 1000, (C[2] - rb) / 1000)
    return np.array([out[h["match"], h["event"]] for h in H], float).reshape(-1, 3)


def hits(folder, keep, off, tmp):
    """All hits of the given matches: H, camera places, kind (0 = useful, 1 = free ball that still slides, 2 = free ball that gets faster; only for learning), acceleration.  Hits that are not free are left out."""
    RD.OFFSET, RD.glob = off, names(keep); a = slide_folder(folder, keep, tmp); H, G = RD.load_hits(folder), RD.load_hits(tmp); free = []
    for h in G: b, f = CL.piece(h, -9, -.004), CL.piece(h, .03, 9); free.append(b[0] <= 5 and not b[1] > .15 and not f[0] > 15)
    acc = np.array([a[h["match"], h["event"]] for h in G]); free = np.array(free, bool); kind = np.r_[np.zeros(len(H), int), np.where(acc[free] <= -1, 1, 2)] if len(G) else np.zeros(len(H), int)
    Z = H + [h for h, f in zip(G, free) if f]; return Z, cams(Z, (folder, tmp), keep), kind, dict(left_out_not_free=int((~free).sum()))


# ---------------------------------------------------------------- learning and errors
def learn(H, cam, kind, out, say=""):
    """Three starts for every filter; the start with the smallest learning error counts (as in all tests before).  All learning hits are one batch."""
    out.mkdir(parents=True, exist_ok=True); S10.GEO = RD.GEO; D = RD.build(H, (0.5,))[0]; D["cam"] = cam
    for name, (v, more) in V.items():
        tr = np.arange(len(H)) if more else np.flatnonzero(kind == 0)
        for j in range(3):
            p = out / f"{v}_s{j}.json"
            if p.exists(): continue
            f = X.switch(v); S10.BATCH = len(tr); t = time.time(); x, on, r = S10.learn(D, tr, tr, f, j, 200, 0.08, 1); q = p.with_suffix(".part"); q.write_text(json.dumps(dict(variant=v, start=j, hits=len(tr), train_mm=1000 * r["train_error"], numbers={k: float(y) for k, y in K.to_params(x, on).items()}))); q.replace(p); print(f"{say}{name} start {j}: {len(tr)} hits, learning error {1000 * r['train_error']:.1f} mm, {time.time() - t:.0f} s", flush=True)


def best(out, v): return min((json.loads((out / f"{v}_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_mm"])


def errors(H, cam, sets):
    """Error (mm) per hit: 0.2 / 0.5 / 1.0 s ahead, and 0.5 s ahead by the time of the forecast.  No number where a forecast is scored = 1000 mm."""
    D = [RD.build(H, HS)[0]] + [RD.build(H, (0.5,), w)[0] for w in T.PARTS.values()]; E, P, bad = {}, {}, 0
    for d in D: d["cam"] = cam
    for tag, out in sets.items():
        for name, (v, _) in V.items():
            f = X.switch(v); th = best(out, v)["numbers"]; x = [1000 * K.launch_rms(th, d, RD.GEO, f.startswith("slip"), threads=1) for d in D]; w = [(d["count"] > 0) & ~np.isfinite(y) for d, y in zip(D, x)]; bad += int(sum(q.sum() for q in w)); x = [np.where(q, 1000.0, y) for q, y in zip(w, x)]; E[name + tag], P[name + tag] = x[0], np.concatenate(x[1:], 1)
    return E, P, bad


# ---------------------------------------------------------------- the tests
def compare(a, b, m):
    """The unchanged comparison of the first test.  Two filters with exactly the same errors (the Wilcoxon test refuses that) count as not better: p = 1."""
    o = np.isfinite(a) & np.isfinite(b)
    if (a[o] != b[o]).any(): return T.compare(a, b, m)
    u = sorted(set(m[o])); return dict(hits=int(o.sum()), a=a[o].mean(), b=b[o].mean(), difference=0.0, low=0.0, high=0.0, p=1.0, hits_better=0, matches=len(u), matches_better=0, by_match={x: [int((m[o] == x).sum()), 0.0] for x in u})


def judge(E, P, m, kind, sp):
    u, s, fast = kind == 0, kind == 1, (kind == 0) & (sp > 1.5); c = lambda a, b, w, j=1: compare(E[a][w, j], E[b][w, j], m[w]); R = dict(primary=c("ours", "rolling", u)); Q = {"1 extended against ours": c("extended", "ours", u), "2 extended against rolling + hop": c("extended", "rolling + hop", u), "3 ours against rolling, numbers of 2026": c("ours (2026)", "rolling (2026)", u)}
    if fast.sum() >= 6: Q["4 extended against ours, faster than 1.5 m/s"] = c("extended", "ours", fast)
    R["sliding"] = [int(s.sum()), len(set(m[s]))]
    if s.sum() >= 15 and len(set(m[s])) >= 5: Q["5 extended against rolling + hop, free balls that still slide"] = c("extended", "rolling + hop", s)
    p = [x["p"] for x in Q.values()]; o = np.argsort(p); h = np.empty(len(p)); h[o] = np.minimum(1, np.maximum.accumulate([(len(p) - i) * p[j] for i, j in enumerate(o)])); good = lambda x, q: bool(q < .05 and x["high"] < 0); R["primary"]["confirmed"] = good(R["primary"], R["primary"]["p"])
    for x, q in zip(Q.values(), h): x.update(holm=q, confirmed=good(x, q))
    R["secondary"] = Q; R["also"] = {f"{t} s ahead: {a} against {b}": c(a, b, u, j) for a, b in (("ours", "rolling"), ("extended", "ours"), ("extended", "rolling + hop"), ("extended (2026)", "ours (2026)"), ("ours", "ours (2026)"), ("extended", "extended (2026)")) for j, t in enumerate(HS)}
    R["also"] |= {f"0.5 s ahead, {k}: ours against rolling": compare(P["ours"][u, j], P["rolling"][u, j], m[u]) for j, k in enumerate(T.PARTS)}
    if s.sum() >= 3: R["also"] |= {f"sliding balls, 0.5 s: {a} against {b}": c(a, b, s) for a, b in (("extended", "ours"), ("ours", "rolling"), ("extended", "rolling + hop"), ("extended (2026)", "rolling + hop (2026)"))}
    big = max(sorted(set(m[u])), key=lambda x: (m[u] == x).sum()); w = u & (m != big); R["also"]["0.5 s ahead, without the match with the most hits: ours against rolling"] = c("ours", "rolling", w)
    R["means"] = {f: dict(useful=[*np.nanmean(E[f][u], 0), *np.nanmean(P[f][u], 0)], sliding=np.nanmean(E[f][s], 0).tolist() if s.any() else []) for f in E}; return R


def show(R):
    line = lambda x: f"{x['b']:6.1f} -> {x['a']:6.1f} mm, {x['difference']:+6.1f} [{x['low']:+.1f}, {x['high']:+.1f}], p = {x['p']:.1e}, better in {x['hits_better']} of {x['hits']} hits and {x['matches_better']} of {x['matches']} matches"
    print("mean error (mm), useful hits    0.2 s   0.5 s   1.0 s  | 0.5 s ahead: " + ", ".join(T.PARTS) + "  | sliding balls 0.2 / 0.5 / 1.0 s"); [print(f"   {f:26s}", "  ".join(f"{y:6.1f}" for y in x["useful"][:3]), " | ", "  ".join(f"{y:6.1f}" for y in x["useful"][3:]), " | ", "  ".join(f"{y:6.1f}" for y in x["sliding"])) for f, x in R["means"].items()]
    print(f"\nPRIMARY TEST, ours against rolling, 0.5 s ahead: {'CONFIRMED' if R['primary']['confirmed'] else 'NOT CONFIRMED'}\n   {line(R['primary'])}\n   by match:", "  ".join(f"{n} hits {d:+.1f}" for n, d in R["primary"]["by_match"].values())); print(f"\nSECONDARY TESTS (Holm over {len(R['secondary'])}); free balls that still slide: {R['sliding'][0]} from {R['sliding'][1]} matches"); [print(f"   {k}: {'confirmed' if x['confirmed'] else 'NOT confirmed'} (corrected p = {x['holm']:.1e})\n      {line(x)}") for k, x in R["secondary"].items()]
    print("\nALSO REPORTED (no test)"); [print(f"   {k}: {line(x)}") for k, x in R["also"].items()]


def prepare(folder, a, b, tmp):
    """Learning hits and test hits; the wall offset comes from the learning matches only."""
    off = offset(folder, a); return hits(folder, a, off, tmp / "slide_learn"), hits(folder, b, off, tmp / "slide_test"), off


def old_hits(tmp): k = sorted(p.stem for p in (T.OLD / "fits").glob("2026-*.npz")); return hits(T.OLD, k, 12.0, tmp / "slide_2026")


def evaluate(folder, a, b, tmp, learned, learned_old):
    (HL, *_), (H, cam, kind, info), off = prepare(folder, a, b, tmp); ok = T.once(H, HL); H, cam, kind = [h for h, x in zip(H, ok) if x], cam[ok], kind[ok]; m, sp = np.array([h["match"] for h in H]), np.array([h["speed"] for h in H]); E, P, bad = errors(H, cam, {"": learned, " (2026)": learned_old}); R = judge(E, P, m, kind, sp); R.update(info, evaluated=time.strftime("%F %T"), offset_mm=off, learning_matches=a, test_matches=b, double=int((~ok).sum()), no_number=bad, useful=int((kind == 0).sum()))
    np.savez(tmp / "result.npz", match=m, kind=kind, speed=sp, **{"E|" + f: x for f, x in E.items()}, **{"P|" + f: x for f, x in P.items()}); (tmp / "result.json").write_text(json.dumps(R, indent=1)); print(f"evaluated {R['evaluated']}: {R['useful']} useful hits, wall offset {off:.1f} mm, double hits left out {R['double']}, errors that are no numbers {bad}\n"); show(R); return R


# ---------------------------------------------------------------- the lock
def changed(): L = SUMS.read_text().splitlines(); return ([] if L[0] == T.versions() else [f"{L[0]} -> {T.versions()}"]) + [n for h, n in (l.split("  ", 1) for l in L[1:]) if not (ROOT / n).exists() or T.digest(ROOT / n) != h]


def lock():
    assert not SUMS.exists() and not NEW.exists(), "locked already, or new matches are already there"; F = [sorted(p for p in ROOT.glob(g) if p.is_file()) for g in FILES]; assert all(F), [g for g, f in zip(FILES, F) if not f]; F = sorted({p for x in F for p in x}); SUMS.write_text(T.versions() + "\n" + "".join(f"{T.digest(p)}  {p.relative_to(ROOT)}\n" for p in F)); print(f"locked: {len(F)} files, {T.versions()[2:]}")


if __name__ == "__main__":
    if A[0] == "lock": lock(); sys.exit()
    B = changed(); print(f"{len(SUMS.read_text().splitlines()) - 1} locked files checked, changed or missing: {B or 'none'}", flush=True)
    if B: sys.exit("stopped: something changed after the lock")
    P, S = order(), T.state(NEW); a, b = split(S, P)
    if A[0] == "read":
        T.wanted, T.LEARNED, T.MUST = wanted, 0, MUST; t = Path(A[1]).read_text().strip(); T.read(lambda p: f"https://seafile.tigers-mannheim.de/d/{t}/files/?" + urllib.parse.urlencode({"p": p, "dl": 1}), float(A[2]), P, NEW)
    elif A[0] == "state": [print(f"   {x['number']:3d}  {x['state']:12s} {x['arrivals']:4d} arrivals {x['useful']:4d} useful  {k}") for k, x in sorted(S.items(), key=lambda y: y[1]["number"])]; print("learning matches:", a and len(a), "  test matches:", b and len(b), "" if b else "(reading is not finished)")
    elif A[0] == "learn": assert a, "the learning matches are not all read"; H, c, k, i = hits(NEW, a, offset(NEW, a), NEW / "slide_learn"); print(f"{len(a)} learning matches, {(k == 0).sum()} useful hits, {(k > 0).sum()} free balls that slide or get faster, wall offset {offset(NEW, a):.1f} mm"); learn(H, c, k, NEW / "learned", "2025: "); H, c, k, i = old_hits(NEW); learn(H, c, k, NEW / "learned_2026", "2026: ")
    elif A[0] == "evaluate": assert b is not None, "reading is not finished"; assert not (NEW / "result.json").exists(), "evaluated already, and this is done only once"; evaluate(NEW, a, b, NEW, NEW / "learned", NEW / "learned_2026")
