"""The hits that were left out ONLY because the ball does not roll freely before the wall.  Every match is forecast with numbers learned without it.  Usage: sliding_hits.py DATA_FOLDER TEMP_FOLDER old|new"""
import sys, os, json, glob, shutil
from pathlib import Path
sys.path.insert(0, "experiments/real_ball")
import numpy as np, real_test as T, real_test_rehearsal as R
from real_learn import folds
from real_data import load_hits
src, tmp, which = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3]; shutil.rmtree(tmp, ignore_errors=True); (tmp / "fits").mkdir(parents=True); kind = {}
for p in sorted(glob.glob(str(src / "fits" / "2026-*.npz"))):
    z = dict(np.load(p)); M, c = z["M"].copy(), {k: i for i, k in enumerate(z["keys"])}
    if len(M):
        g = lambda k: M[:, c[k]]; others = (np.abs(g("stop")) < 100) & (g("goal") != 1) & (g("seen_before") > .8) & (g("seen_after") > .8) & (g("robot") > 200) & (g("height") < 40) & (g("vn") >= 600); a = g("a_before")
        # an event counts only when no camera view of it is useful
        use = {e for e in g("event")[g("useful") == 1]}; new = others & ~((a > -1000) & (a < 400)) & np.array([e not in use for e in g("event")]); M[:, c["useful"]] = new
        for v in M[new]: kind[os.path.basename(p)[8:-4], int(v[c["event"]])] = v[c["a_before"]] / 1000
    z["M"] = M; np.savez(tmp / "fits" / os.path.basename(p), **z); os.symlink(src / os.path.basename(p), tmp / os.path.basename(p))
H = load_hits(tmp); m = np.array([h["match"] for h in H]); a = np.array([kind[h["match"], h["event"]] for h in H]); print(len(H), "hits in", len(set(m)), "matches; acceleration before the hit (m/s2):", np.round(np.sort(a), 1))
names = ("roll", "roll+mu", "slip", "slip+mu", "imm", "imm+mu"); num = T.numbers(); fold = {}
if which == "old":
    G = load_hits()
    for i, te in folds(G).items():
        if i != "all": fold[G[te[0]]["match"]] = i
E, P = {f: np.full((len(H), 3), np.nan) for f in names}, {f: np.full((len(H), 3), np.nan) for f in names}
for u in sorted(set(m)):
    i = fold.get(u, "all"); q = np.flatnonzero(m == u); M = {}
    for f in names: r = min((json.loads(((T.OLD / "learned_imm" if f.startswith("imm") else R.OUT) / f"{f}_fold{i}_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_error"]); M[f] = dict(engine="immkf" if f.startswith("imm") else "slipkf", slip=f.startswith("slip"), numbers=r["numbers"])
    e, p, bad = T.errors([H[k] for k in q], M); assert not sum(bad.values())
    for f in names: E[f][q], P[f][q] = e[f], p[f]
sets = {"all left-out hits": np.ones(len(H), bool), "ball still brakes hard (below -1 m/s2)": a <= -1, "ball gets faster (above +0.4 m/s2)": a >= .4}
for t, s in sets.items():
    if s.sum() < 3: continue
    print(f"\n{t}: {s.sum()} hits, {len(set(m[s]))} matches      0.2 s  0.5 s  1.0 s | 0.5 s: before, over, after the hit"); [print(f"   {f:8s}", "  ".join(f"{x:6.1f}" for x in np.nanmean(E[f][s], 0)), " | ", "  ".join(f"{x:6.1f}" for x in np.nanmean(P[f][s], 0))) for f in names]
    for x, y in (("slip+mu", "roll+mu"), ("slip", "roll"), ("slip+mu", "imm")):
        r = T.compare(E[x][s, 1], E[y][s, 1], m[s]); print(f"   {x} against {y}, 0.5 s: {r['difference']:+.1f} mm [{r['low']:+.1f}, {r['high']:+.1f}], better in {r['hits_better']} of {r['hits']} hits, {r['matches_better']} of {r['matches']} matches, p {r['p']:.2g}")
np.savez(tmp / "errors.npz", match=m, a=a, **{"E|" + f: E[f] for f in names}, **{"P|" + f: P[f] for f in names})
