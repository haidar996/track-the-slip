"""Table of the additions of the extended filter (after learn.py).   table.py real | sim | ball
Rule of the plan: an addition stays only if it helps in the case it is made for (95 % interval below zero) and costs at most 1 mm in the normal cases."""
import sys, os, json, glob; sys.dont_write_bytecode = True
from pathlib import Path
WHAT = sys.argv[1]; sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn as LE
import numpy as np
K, R, OUT, HS = LE.K, LE.R, LE.OUT, LE.HS
best = lambda pat, key="train_mm": min((json.loads(Path(p).read_text()) for p in glob.glob(str(pat))), key=lambda r: r[key])
boot = lambda d: np.percentile(d[np.random.default_rng(0).integers(0, len(d), (20000, len(d)))].mean(1), [2.5, 97.5])


def real():
    from real_data import build, GEO
    from real_learn import interval
    H, normal = LE.data("both"); m = np.array([h["match"] for h in H]); a = np.r_[np.zeros(normal.sum()), np.load(LE.SLIDE / "errors.npz")["a"]]; assert (np.load(LE.SLIDE / "errors.npz")["match"] == m[~normal]).all(); C = np.load(OUT / "clean.npz"); ok = C["free"] & ~(C["kink_after"] > 15); parts = {"normal hits": normal, "still slide before the wall": ~normal & (a <= -1), "still slide before the wall, nobody pushed or touched the ball (clean.py)": ~normal & (a <= -1) & ok}
    E, NUM = {}, {}; D3 = build(H, HS)[0]; D3["cam"] = LE.cams(H); FO90 = LE.folds([h for h, n in zip(H, normal) if n])[0]
    for f, name in (("slip+mu", "none"), ("roll+mu", "roll")):                                    # the known filters, learned on the 90 normal hits; the 30 other hits with the numbers of the same fold
        e = np.full((len(H), 3), np.nan); match = {H[te[0]]["match"]: i for i, te in FO90.items()}; NUM["normal", name] = []
        for u in sorted(set(m)): r = best(R / f"outputs/real_ball/learned_v2/{f}_fold{match.get(u, 'all')}_s?.json", "train_error"); q = np.flatnonzero(m == u); e[q] = 1000 * K.launch_rms(r["numbers"], D3, GEO, f.startswith("slip"), ids=q, threads=1); NUM["normal", name].append(r["numbers"])
        E["normal", name] = e
    for kind in ("normal", "both", "free"):
        HK = LE.data(kind)[0]; FO = LE.folds(HK)[0]
        for v in sorted({p.name.split("_fold")[0] for p in (OUT / f"real_{kind}").glob("*.json")}, key=lambda x: (x.count("+"), x)):
            if (kind, v) in E or any(len(glob.glob(str(OUT / f"real_{kind}" / f"{v}_fold{i}_s?.json"))) < 3 for i in FO): continue
            e = np.full((len(H), 3), np.nan); NUM[kind, v] = []
            for i, te in FO.items():
                r = best(OUT / f"real_{kind}" / f"{v}_fold{i}_s?.json"); u = HK[te[0]]["match"]; q = np.flatnonzero(m == u); slip = not v.startswith("roll"); e[q] = 1000 * K.launch_rms(r["numbers"], D3, GEO, slip, ids=q, threads=1); NUM[kind, v].append(r["numbers"])
            if kind != "both":                                                                   # matches that have only left-out hits: numbers of the fold with the smallest learning error (they have no hit of these matches)
                rest = np.setdiff1d(np.arange(len(H)), np.concatenate([np.flatnonzero(m == HK[te[0]]["match"]) for te in FO.values()]))
                if len(rest): r = min((best(OUT / f"real_{kind}" / f"{v}_fold{i}_s?.json") for i in FO), key=lambda r: r["train_mm"]); e[rest] = 1000 * K.launch_rms(r["numbers"], D3, GEO, not v.startswith("roll"), ids=rest, threads=1)
            E[kind, v] = e
    print("Error 0.5 s ahead (mm); every match is forecast with numbers that were learned without it.  Differences with 95 % interval over matches.")
    for t, s in parts.items():
        print(f"\n{t}: {s.sum()} hits, {len(set(m[s]))} matches\n   {'learned on':12s} {'filter':24s} {'0.2 s':>6s} {'0.5 s':>6s} {'1.0 s':>6s}   against the rolling filter      against our filter (none, learned on the normal hits)")
        for (kind, v), e in E.items():
            x = []
            for ref in (E["normal", "roll"], E["normal", "none"]): d = e[s, 1] - ref[s, 1]; o = np.isfinite(d); lo, hi = interval(d[o], m[s][o]); x.append(f"{d[o].mean():+6.1f} [{lo:+6.1f}, {hi:+6.1f}]")
            print(f"   {dict(normal='90 normal', both='90 + 30', free='90 + free')[kind]:12s} {v:24s} " + " ".join(f"{q:6.1f}" for q in np.nanmean(e[s], 0)) + "   " + "        ".join(x))
    print("\nLearned numbers, median (range) over the matches left out:")
    for (kind, v), n in NUM.items():
        k = [x for x in ("lam", "kap", "hop", "ef", "grip", "cn", "b0", "b1", "vb", "pb", "e_wall", "beta", "mu_s", "mu_w", "s_m", "s0") if x in n[0]]; print(f"   {kind:7s} {v:24s} " + "  ".join(f"{x} {np.median([q[x] for q in n]):.2f} ({min(q[x] for q in n):.2f}-{max(q[x] for q in n):.2f})" for x in k))
    np.savez(OUT / "real_table.npz", match=m, normal=normal, a=a, **{f"{k}|{v}": e for (k, v), e in E.items()})


def sim():
    print("Error 0.5 s ahead (mm) in the simulators; differences against our filter (none) and the rolling filter, 95 % interval over launches")
    for d in sorted(OUT.glob("sim_*")):
        s, c = d.name.split("_", 2)[1:]; vs = sorted({p.name.split("_s")[0] for p in d.glob("*.json")}, key=lambda x: (x.count("+"), x)); ref = {n: best(R / f"outputs/step3/{s}_{c}/{f}_s?.json", "train_error") for n, f in (("none", "slip+mu"), ("roll", "roll+mu"))}
        for t, key in ((f"learned on {s}, tested on {s} (75 launches)", "error_mm"), ("learned on B, tested on C (150 launches)", "error_C_mm")):
            if key == "error_C_mm" and s != "B": continue
            if key == "error_mm": base = {n: np.array(r["test_mm"], float)[:, 1] for n, r in ref.items()}
            else: D = LE.K.make_data(LE.RS.records("C", c, LE.S10.SPLIT["val"] + LE.S10.SPLIT["test"]), HS, LE.S10.prepare); base = {n: 1000 * K.launch_rms(r["numbers"], D, LE.SIM_GEO, n == "none", threads=2)[:, 1] for n, r in ref.items()}
            print(f"\ncamera {c}, {t}: rolling filter {np.nanmean(base['roll']):.1f}, our filter {np.nanmean(base['none']):.1f}")
            for v in vs:
                r = best(d / f"{v}_s?.json"); n = len(list(d.glob(f"{v}_s?.json"))); e = np.array(r[key], float)[:, 1]; x = []
                for b in ("none", "roll"): q = e - base[b]; q = q[np.isfinite(q)]; lo, hi = boot(q); x.append(f"{q.mean():+6.1f} [{lo:+5.1f}, {hi:+5.1f}]")
                print(f"   {v:24s} {np.nanmean(e):6.1f}   against none {x[0]}   against rolling {x[1]}   ({n} starts; " + " ".join(f"{k} {r['numbers'][k]:.2f}" for k in ("lam", "kap", "hop", "ef", "grip", "cn", "b0", "b1", "vb", "pb", "s_m", "e_wall", "mu_w") if k in r["numbers"]) + ")")


def ball():
    """Limit 6: a hollow ball.  Only the inertia number is learned, from a few launches of this ball; everything else as learned on B with the solid ball."""
    from scipy.optimize import minimize_scalar
    LE.S10.SETS.update({b: f"step6_ball/{b}" for b in ("solid", "hollow")})
    for c in ("ideal", "all_real"):
        num = best(R / f"outputs/step3/B_{c}/slip+mu_s?.json", "train_error")["numbers"]; rol = best(R / f"outputs/step3/B_{c}/roll+mu_s?.json", "train_error")["numbers"]
        for b, true in (("hollow", 2 / 3), ("solid", 0.4)):
            D = K.make_data(LE.RS.records(b, c, LE.S10.SPLIT["test"]), HS, LE.S10.prepare); n = D["n"]; f = lambda k, ids: 1000 * K.launch_rms(num | dict(kap=k), D, LE.SIM_GEO, True, ids=ids, threads=2)[:, 1]; e0, e1 = f(.4, np.arange(n)), f(true, np.arange(n)); er = 1000 * K.launch_rms(rol, D, LE.SIM_GEO, False, threads=2)[:, 1]
            print(f"\n{b} ball, camera {c}, {n} launches: rolling filter {np.nanmean(er):.1f}; our filter with the constant of a solid ball {np.nanmean(e0):.1f}, with the true constant {np.nanmean(e1):.1f} mm")
            for size in (5, 10, 25):
                got, val, dif = [], [], []
                for draw in range(10):
                    p = np.random.default_rng([7, draw]).permutation(n); tr, te = p[:size], p[size:]; grid = np.arange(.2, 1.01, .05); g = [np.nanmean(f(k, tr)) for k in grid]; k0 = grid[int(np.argmin(g))]; k = minimize_scalar(lambda k: np.nanmean(f(k, tr)), bounds=(max(.2, k0 - .05), min(1., k0 + .05)), method="bounded", options=dict(xatol=2e-3)).x; got.append(k); e = f(k, te); val.append(np.nanmean(e)); dif.append(np.nanmean(e - e0[te]))
                print(f"   learned from {size:2d} launches (10 random draws): constant {np.median(got):.2f} ({min(got):.2f}-{max(got):.2f}), error on the other launches {np.mean(val):.1f} mm ({min(val):.1f}-{max(val):.1f}), against the constant of a solid ball {np.mean(dif):+.1f} mm")


dict(real=real, sim=sim, ball=ball)[WHAT]()
