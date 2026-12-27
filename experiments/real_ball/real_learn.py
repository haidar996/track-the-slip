"""Our locked filters learn their numbers on real wall hits; every match is forecast only with numbers that were learned WITHOUT it (leave one match out).
Same learning program and settings as in the main test (step_10b_learn.learn: 200 steps, 3 starts, the start with the smallest learning error counts, goal = error 0.5 s ahead).
Only difference: all learning hits are one batch, because there are fewer than 100 (main test: batches of 70 of 350 launches).
Run with: python3 -W ignore -B real_learn.py learn --filters roll+mu,slip+mu [--folds 0,1,...,all]      then: python3 -W ignore -B real_learn.py result"""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from real_data import load_hits, build, straight, GEO, FOLDER, ROOT                              # also makes the project folder known
import slipkf as K, step_10b_learn as S10
S10.GEO = GEO; OUT = FOLDER / "learned_v2"; HS = (0.2, 0.5, 1.0)


def folds(H): m = np.array([h["match"] for h in H]); return {str(i): np.flatnonzero(m == x) for i, x in enumerate(sorted(set(m)))} | {"all": np.zeros(0, int)}


def learn(a):
    H = load_hits(); D = build(H, (0.5,))[0]; FO = folds(H); t0 = time.time(); want = a.folds.split(",") if a.folds else list(FO); OUT.mkdir(parents=True, exist_ok=True)
    for f in a.filters.split(","):
        for i in want:
            tr = np.setdiff1d(np.arange(len(H)), FO[i]); S10.BATCH = len(tr)
            for j in range(3):
                out = OUT / f"{f}_fold{i}_s{j}.json"
                if out.exists(): continue
                if time.time() - t0 > 60 * a.minutes: print("time limit"); return
                t = time.time(); v, on, r = S10.learn(D, tr, tr, f, j, 200, 0.08, 1); th = K.to_params(v, on); out.write_text(json.dumps(dict(filter=f, fold=i, start=j, n_train=len(tr), left_out=FO[i].tolist(), train_error=r["train_error"], first_error=r["val"][0][1], skipped=r["skipped_steps"], at_bound=r["at_bound"], numbers={k: float(th[k]) for k, o in zip(K.NAMES, on) if o}, seconds=time.time() - t)))
                print(f"{f:8s} without match {i:3s} start {j}: learning error {1000 * r['val'][0][1]:.1f} -> {1000 * r['train_error']:.1f} mm, at bound {r['at_bound']}, {time.time() - t:.0f} s", flush=True)


def interval(d, m, n=20000):
    """95 % interval of the mean over the hits.  Whole matches are drawn, because hits of one match are not independent."""
    u = sorted(set(m)); S, N = np.array([d[m == x].sum() for x in u]), np.array([(m == x).sum() for x in u]); i = np.random.default_rng(0).integers(0, len(u), (n, len(u))); return np.percentile(S[i].sum(1) / N[i].sum(1), [2.5, 97.5])


def result(a):
    """Rules (draft plan, written before any comparison was seen): error = RMS of the forecast error of one hit, then the mean over the hits; main comparison slip+mu against roll+mu, 0.5 s ahead;
    better if the one-sided Wilcoxon test gives p < 0.05 AND the 95 % interval of the mean difference is below zero."""
    from scipy.stats import wilcoxon
    H = load_hits(); FO = folds(H); m = np.array([h["match"] for h in H]); sp = np.array([h["speed"] for h in H]); D = build(H, HS)[0]; E, P = {}, {}; todo = a.filters.split(",")
    parts = {"hit comes later": (-1.0, -0.5), "over the hit": (-0.5, 0.0), "after the hit": (0.0, 1.0)}; DP = {k: build(H, (0.5,), v)[0] for k, v in parts.items()}
    for f in todo:
        slip = f.startswith("slip"); e, p, best = np.full((len(H), 3), np.nan), np.full((len(H), 3), np.nan), []
        for i, te in FO.items():
            if i == "all": continue
            r = min((json.loads((OUT / f"{f}_fold{i}_s{j}.json").read_text()) for j in range(3)), key=lambda x: x["train_error"]); assert r["left_out"] == te.tolist() and r["n_train"] == len(H) - len(te); best.append(r)
            e[te] = 1000 * K.launch_rms(r["numbers"], D, GEO, slip, ids=te, threads=1); p[te] = 1000 * np.stack([K.launch_rms(r["numbers"], d, GEO, slip, ids=te, threads=1)[:, 0] for d in DP.values()], 1)
        E[f], P[f] = e, p; print(f"{f}: learned numbers, median and range over the {len(best)} runs:", "  ".join(f"{k} {np.median(x):.3f} ({min(x):.3f}-{max(x):.3f})" for k in best[0]["numbers"] for x in [[r["numbers"][k] for r in best]]))
    for f in [f for f in ("roll+mu", "slip+mu") if f in todo]:
        th = min((json.loads((ROOT / f"outputs/step3/B_all_real/{f}_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_error"])["numbers"]; s = f.startswith("slip"); E[f + " (simulator B)"] = 1000 * K.launch_rms(th, D, GEO, s, threads=1); P[f + " (simulator B)"] = 1000 * np.stack([K.launch_rms(th, d, GEO, s, threads=1)[:, 0] for d in DP.values()], 1)
    E["straight on"] = 1000 * straight(H, HS); P["straight on"] = 1000 * np.stack([straight(H, (0.5,), v)[:, 0] for v in parts.values()], 1)
    print(f"\n{len(H)} real hits, {len(set(m))} matches.  Mean error (mm)      0.2 s   0.5 s   1.0 s   | 0.5 s ahead:  " + "   ".join(parts)); [print(f"   {f:32s}", "  ".join(f"{x:6.1f}" for x in np.nanmean(E[f], 0)), "  | ", "         ".join(f"{x:6.1f}" for x in np.nanmean(P[f], 0))) for f in E]
    for f, g in [x for x in (("slip+mu", "roll+mu"), ("slip", "roll"), ("roll+mu", "roll"), ("slip+mu", "slip")) if set(x) <= set(todo)]:
        print(f"\n{f} minus {g}:")
        for j, h in enumerate(HS): d = E[f][:, j] - E[g][:, j]; o = np.isfinite(d); d, q = d[o], m[o]; lo, hi = interval(d, q); print(f"   {h} s: {d.mean():+.1f} mm [{lo:+.1f}, {hi:+.1f}] ({100 * d.mean() / np.nanmean(E[g][o, j]):+.0f} %), p = {wilcoxon(d, alternative='less').pvalue:.1e}, smaller error in {(d < 0).sum()} of {len(d)} hits and {sum(d[q == x].mean() < 0 for x in set(q))} of {len(set(q))} matches")
        d = E[f][:, 1] - E[g][:, 1]; print("   0.5 s, by match:", "  ".join(f"{(m == x).sum()} hits {d[m == x].mean():+.1f}" for x in sorted(set(m))))
        print("   0.5 s, by speed:", "  ".join(f"{lo}-{hi} m/s ({s.sum()}): {E[g][s, 1].mean():.1f} -> {E[f][s, 1].mean():.1f}" for lo, hi in ((0.6, 1.0), (1.0, 1.7), (1.7, 9)) for s in [(sp >= lo) & (sp < hi)]))
        for k, x in enumerate(parts): d = P[f][:, k] - P[g][:, k]; o = np.isfinite(d); lo, hi = interval(d[o], m[o]); print(f"   0.5 s, {x}: {d[o].mean():+.1f} mm [{lo:+.1f}, {hi:+.1f}], smaller in {(d[o] < 0).sum()} of {o.sum()}")
    np.savez(OUT / "result.npz", match=m, speed=sp, **{"E|" + f: x for f, x in E.items()}, **{"P|" + f: x for f, x in P.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=("learn", "result")); ap.add_argument("--filters", default="roll+mu,slip+mu,roll,slip"); ap.add_argument("--folds", default=""); ap.add_argument("--minutes", type=float, default=60); a = ap.parse_args()
    (learn if a.what == "learn" else result)(a)
