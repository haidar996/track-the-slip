"""Does the lead of the slip filter also hold for wall hits that our selection leaves out?  Only 37 % of the arrivals are "useful".  Two rules may look arbitrary: speed at least 0.6 m/s, and seen in more than 80 % of the images.

RULES, written before the first run (2026-12-27); nobody has seen an error of these hits:
  Hits      : in the 20 + 20 matches of the two locked tests, hits that break exactly ONE of these two rules and keep all others:
                slow : speed towards the wall 0.3 to 0.6 m/s
                seen : seen in 50 to 80 % of the images before or after the hit (all other views of this hit are not useful)
  Filters   : slip + mu against rolling + mu with the locked constants of each event.  Nothing is learned.
  Main test : both events and both kinds together, 0.5 s ahead.  Confirmed if the one-sided Wilcoxon test gives p < 0.05 and the 95 % interval (bootstrap over whole matches) is below zero.
  Reported  : each kind and each event, 0.2 and 1.0 s ahead, too, whatever comes out.
Usage: python3 -W ignore -B looser.py"""
import sys, json, glob as G; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/real_ball"), str(R)]
import numpy as np, real_data as RD, real_test as T
K = RD.K; HS = (0.2, 0.5, 1.0); Y5 = R / "outputs/real_ball_2025"; J = json.loads((Y5 / "result.json").read_text()); OUT = R / "outputs/review_paper"


class names:
    def __init__(s, keep): s.keep = keep
    def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(s.keep) if (Path(p).parent / f"{k}.npz").exists()]


def choose(folder, keep, kind, out):
    """A copy of the lists of hits in which "useful" marks the hits of this kind."""
    (out / "fits").mkdir(parents=True, exist_ok=True); n = 0
    for k in keep:
        z = dict(np.load(folder / "fits" / f"{k}.npz")); M, c = z["M"].copy(), {x: i for i, x in enumerate(z["keys"])}
        if len(M):
            g = lambda x: M[:, c[x]]; use = {e for e in g("event")[g("useful") == 1]}; s = np.minimum(g("seen_before"), g("seen_after"))
            rest = (np.abs(g("stop")) < 100) & (g("goal") != 1) & (g("robot") > 200) & (g("height") < 40) & (g("a_before") > -1000) & (g("a_before") < 400); new = rest & np.array([e not in use for e in g("event")])
            new &= (s > .8) & (g("vn") > 300) & (g("vn") < 600) if kind == "slow" else (s >= .5) & (s <= .8) & (g("vn") >= 600); M[:, c["useful"]] = new; n += len(set(g("event")[new]))
        z["M"] = M; np.savez(out / "fits" / f"{k}.npz", **z); l = out / f"{k}.npz"; l.exists() or l.symlink_to((folder / f"{k}.npz").resolve())
    return n


def constants(y):
    if y == "2026": q = json.loads(Path(T.LOCKED).read_text()); return q["slip+mu"]["numbers"], q["roll+mu"]["numbers"]
    f = lambda v: {k: x for k, x in min((json.loads((Y5 / f"learned/{v}_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_mm"])["numbers"].items() if k in K.SPEC}; return f("none"), f("roll")


if __name__ == "__main__":
    A = []
    for y in ("2026", "2025"):
        folder, keep = (T.NEW, sorted(Path(f).stem for f in G.glob(str(T.NEW / "20*.npz")))) if y == "2026" else (Y5, J["test_matches"]); RD.OFFSET = 12.0 if y == "2026" else J["offset_mm"]; s, r = constants(y)
        RD.glob = G if y == "2026" else names(keep); H = RD.load_hits(folder); D = RD.build(H, HS)[0]; print(f"check {y}: the {len(H)} useful hits, slip {1000 * np.nanmean(K.launch_rms(s, D, RD.GEO, True, threads=1)[:, 1]):.1f}, rolling {1000 * np.nanmean(K.launch_rms(r, D, RD.GEO, False, threads=1)[:, 1]):.1f} mm")
        for kind in ("slow", "seen"):
            tmp = OUT / f"tmp_{y}_{kind}"; n = choose(folder, keep, kind, tmp); RD.glob = names(keep); H = RD.load_hits(tmp); D = RD.build(H, HS)[0]; a, b = 1000 * K.launch_rms(s, D, RD.GEO, True, threads=1), 1000 * K.launch_rms(r, D, RD.GEO, False, threads=1); assert n == len(H)
            A.append((y, kind, a, b, np.array([y + h["match"] for h in H])))
    def show(text, S, j):
        a, b, m = (np.concatenate([x[i] for x in S]) for i in (2, 3, 4)); o = np.isfinite(a[:, j]) & np.isfinite(b[:, j]); q = T.compare(a[o, j], b[o, j], m[o]); print(f"   {text:34s} {HS[j]} s: {o.sum():4d} hits, {q['matches']:2d} matches; rolling {b[o, j].mean():6.1f}, slip {a[o, j].mean():6.1f} mm, difference {q['difference']:+6.1f} [{q['low']:+.1f}, {q['high']:+.1f}], p = {q['p']:.1e}, better in {(a[o, j] < b[o, j]).sum()} hits and {q['matches_better']} matches"); return q
    q = show("MAIN: all", A, 1); print("   ->", "CONFIRMED" if q["p"] < .05 and q["high"] < 0 else "NOT CONFIRMED")
    for j in (0, 2): show("all", A, j)
    for i in range(4): show(f"{A[i][0]} {A[i][1]}", A[i:i + 1], 1)
    for k in ("slow", "seen"): show(k + ", both events", [x for x in A if x[1] == k], 1)
    np.savez_compressed(OUT / "looser.npz", **{f"{y}|{k}|{n}": v for y, k, a, b, m in A for n, v in (("slip", a), ("rolling", b), ("match", m))})
