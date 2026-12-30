"""All methods on the same real hits: one table for the comparison in the centre of the paper (2026-12-29).  Nothing is learned or chosen here: stored errors per hit of the tests and of the analyses after them are put side by side.
GROUPS, by the question "which slip does the method use right after a bounce?" (a property of the method, not of its result):
  none    rolling filter: the ball never slides
  other   the ball slides, but the spin before the bounce does not matter: IMM (one constant deceleration, no amount of slip), forgets (spin set to zero, slip = new speed)
  known   the amount comes from the rolling before the bounce (our law), from a learned constant, from the new positions (rolling filter until the 5th picture, then path fit), or from recorded hits (network on the rolling filter)
  both    our filter and something more: then path fit, extended filter, network on top
Printed: mean error 0.2 / 0.5 / 1.0 s ahead, median, difference to the rolling filter with the 95 % interval over whole matches; every method of 'known' against every method of 'none' and 'other'.
Run from ball_estimation/ (after forgets_2025.py and combine.py):  python3 -W ignore -B experiments/all_methods_2026-12-29/all_methods.py"""
import os; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import sys, json, re; sys.dont_write_bytecode = True; sys.argv = sys.argv[:1]
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "experiments/review_7_2026-12-29"))
import numpy as np, learn_place as LP
Q, K = LP.Q, LP.K; RD, T = Q.RD, Q.T; load = lambda p: np.load(R / p, allow_pickle=True); Y5 = "outputs/real_ball_2025/"; z6, z5 = load("outputs/real_ball_test/result.npz"), load(Y5 + "result.npz"); u = z5["kind"] == 0; X6, F5, C, CF = load("outputs/review_extended_2026/result.npz"), load(Y5 + "fair/errors.npz"), load("outputs/review_constant_slip/result.npz"), load("outputs/review_7/compare_test.npz"); S7 = json.loads((R / "experiments/review_7_2026-12-29/constants.json").read_text())
assert list(X6["match"]) == list(z6["match"]) == list(CF["2026|match"]) and list(z5["match"][u]) == list(F5["match"]) == list(CF["2025|match"])
LOG = {y + s: (R / f"logs/real_ball_net_fair_{y}{t}.log").read_text() for y in ("2026", "2025") for s, t in (("", ""), ("s", "_slip"))}
def many(y, s): v = {k: np.mean([float(x) for x in re.findall(rf"^   {k} seed \d: .*?-> (\S+) mm", LOG[y + s], re.M)]) for k in ("pooled", "tuned")}; k = min(v, key=v.get); return load(f"{Y5}net_fair/{y}_{k}{'_slip' if s else ''}.npy").mean(0)          # the way to learn with the smaller validation error, as in add_net.py
def half(e): return np.c_[np.full(len(e), np.nan), e, np.full(len(e), np.nan)]                                              # path fit: only 0.5 s ahead


def then_fit(y):
    """Our filter until the fifth picture after the hit, then the path fit (combine.py)."""
    H, TH = Q.event(y, "test"); n = len(H); D, when = RD.build(H, (0.5,)); F = Q.Fits(H, D, when); good = Q.second_wall(H, F); use = F.use.copy(); use[F.f] = good; ok = D["ok"].reshape(-1).astype(bool); mask = lambda o: D | dict(ok=np.ascontiguousarray(o, np.uint8).reshape(D["ok"].shape), count=np.bincount(F.hit, o, n).astype(int)[:, None]); Q.run(F, "prior", np.array(S7["path_fit"][y]["prior"]["th"]), n); fit = Q.rms(F, good, n); nb, nr = mask(use)["count"][:, 0], mask(ok & ~use)["count"][:, 0]; r = LP.errors("slip", TH["slip"], mask(ok & ~use)); c = np.sqrt((np.where(nb, fit, 0) ** 2 * nb + np.where(nr, r, 0) ** 2 * nr) / np.maximum(nb + nr, 1)); c[nb + nr == 0] = np.nan; return c


E = {"2026": {"rolling": z6["E|roll+mu"], "imm": z6["E|imm+mu"], "forgets": load("experiments/review_2026-12-25/spinmem/real_forget.npy"), "constant": C["2026|constant"][:, :3], "ours": z6["E|slip+mu"], "rolling, then fit": half(CF["2026|both"]), "ours, then fit": half(then_fit("2026")), "extended": X6["extended"],
              "network on rolling, few": load(Y5 + "net/2026_90.npy"), "network on rolling, many": many("2026", ""), "network on ours, few": load(Y5 + "net_fair/2026_own_slip.npy").mean(0), "network on ours, many": many("2026", "s")},
     "2025": {"rolling": z5["E|rolling"][u], "imm": F5["IMM+mu"][:, :3], "forgets": np.load(R / "outputs/all_methods/forgets_2025.npy"), "constant": C["2025|constant"][:, :3], "ours": z5["E|ours"][u], "rolling, then fit": half(CF["2025|both"]), "ours, then fit": half(then_fit("2025")), "extended": z5["E|extended"][u],
              "network on rolling, few": load(Y5 + "net/2025_40.npy"), "network on rolling, many": many("2025", ""), "network on ours, few": load(Y5 + "net_fair/2025_own_slip.npy").mean(0), "network on ours, many": many("2025", "s")}}
GROUP = {"none": ("rolling",), "other": ("imm", "forgets"), "known": ("ours", "constant", "rolling, then fit", "network on rolling, few", "network on rolling, many"), "both": ("ours, then fit", "extended", "network on ours, few", "network on ours, many")}; OUT = {}
keep = ("difference", "low", "high", "hits_better", "hits", "matches_better", "matches"); num = lambda g: {k: (float if k in keep[:3] else int)(g[k]) for k in keep}
for y, m in (("2026", z6["match"]), ("2025", z5["match"][u])):
    r = OUT[y] = dict(hits=len(m), matches=len(set(m)), mean={k: [None if np.isnan(v).all() else float(np.nanmean(v)) for v in e.T] for k, e in E[y].items()}, median={k: float(np.nanmedian(e[:, 1])) for k, e in E[y].items()}, against_rolling={}, known_against={}, one_second={})
    print(f"\n===== {y}: {len(m)} hits, {len(set(m))} matches.  Mean error 0.2 / 0.5 / 1.0 s ahead (median 0.5 s); 0.5 s ahead against the rolling filter")
    for g, L in GROUP.items():
        for k in L:
            c = r["against_rolling"][k] = num(T.compare(E[y][k][:, 1], E[y]["rolling"][:, 1], m)) if k != "rolling" else None
            print(f"   {g:6s}{k:26s}" + " / ".join("  -- " if v is None else f"{v:5.1f}" for v in r["mean"][k]) + f"   ({r['median'][k]:.1f})" + ("" if c is None else f"   {c['difference']:+6.1f} [{c['low']:+.1f}, {c['high']:+.1f}], better in {c['matches_better']} of {c['matches']} matches"))
    print("   every method that knows the slip against every method that does not (0.5 s ahead)")
    for a in GROUP["known"]:
        for b in GROUP["none"] + GROUP["other"]: c = r["known_against"][f"{a} - {b}"] = num(T.compare(E[y][a][:, 1], E[y][b][:, 1], m)); print(f"      {a:26s} - {b:8s} {c['difference']:+6.1f} [{c['low']:+.1f}, {c['high']:+.1f}], {c['matches_better']} of {c['matches']} matches" + ("" if c["high"] < 0 else "      <- interval includes zero"))
np.savez_compressed(R / "outputs/all_methods/real.npz", **{f"{y}|{k}": v for y, e in E.items() for k, v in e.items()}, **{"2026|match": z6["match"], "2025|match": z5["match"][u]}); (R / "outputs/all_methods/real.json").write_text(json.dumps(OUT, indent=1))
