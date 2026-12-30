"""Review 8: the headline numbers of the paper once more, from the stored errors of the single launches and hits, written from scratch (none of our analysis programs is imported).
Mean, difference, one-sided Wilcoxon test, 95 % bootstrap interval (launches in simulation, whole matches on real balls), better / total, sign-flip test over matches, Holm over the seven tests of the final simulation test."""
import json, numpy as np
from pathlib import Path
from scipy.stats import wilcoxon
R = Path(__file__).resolve().parents[2]; g = np.random.default_rng(2026)


def boot(d, unit=None, n=10000):
    if unit is None: b = np.concatenate([d[g.integers(0, len(d), (500, len(d)))].mean(1) for _ in range(n // 500)])
    else:
        u = np.unique(unit); s = np.array([d[unit == a].sum() for a in u]); c = np.array([(unit == a).sum() for a in u]); i = g.integers(0, len(u), (n, len(u))); b = s[i].sum(1) / c[i].sum(1)
    return np.percentile(b, [2.5, 97.5])


def line(name, a, b, unit=None):
    ok = ~np.isnan(a + b); a, b = a[ok], b[ok]; d = a - b; lo, hi = boot(d, None if unit is None else unit[ok]); p = wilcoxon(d, alternative="less").pvalue
    s = f"{name:58s} {b.mean():6.1f} -> {a.mean():6.1f}   {d.mean():+6.1f} [{lo:+.1f}, {hi:+.1f}]  {100 * d.mean() / b.mean():+.0f} %   p {p:.0e}   better {(d < 0).sum()} of {len(d)}   medians {np.median(b):.1f} -> {np.median(a):.1f}"
    if unit is not None: m = np.array([d[unit[ok] == u].mean() for u in np.unique(unit[ok])]); s += f"   matches {(m < 0).sum()} of {len(m)}, sign flip p {2 / 2 ** len(m):.1e}" if (m < 0).all() else f"   matches {(m < 0).sum()} of {len(m)}"
    print(s); return p


def sim(t, c, k, h=1): return np.nanmean(np.array(json.loads((R / f"outputs/step8/final_B_{t}_{c}.json").read_text())["errors"][k], float), 0)[:, h]


print("FINAL TEST IN SIMULATION (learned on B)"); C = lambda k, c="all_real", h=1: sim("C", c, k, h)
line("primary: C, realistic, 0.5 s, slip+mu against roll+mu", C("slip+mu"), C("roll+mu"))
for h, n in ((0, "0.2 s"), (2, "1.0 s")): line(f"   the same {n} ahead", C("slip+mu", h=h), C("roll+mu", h=h))
P = {"C ideal (roll+mu+E)": line("C, ideal", C("slip+mu", "ideal"), C("roll+mu+E", "ideal")), "C noise": line("C, noise", C("slip+mu", "noise"), C("roll+mu", "noise")), "C plane": line("C, realistic, plane", C("slip+mu", "all_plane"), C("roll+mu", "all_plane")),
     "C silent (roll)": line("C, silent dropouts", C("slip+mu", "dropout_silent_noisy"), C("roll", "dropout_silent_noisy")), "C knet": line("C, realistic, against KalmanNet", C("slip+mu"), C("knet")), "B": line("B, realistic", sim("B", "all_real", "slip+mu"), sim("B", "all_real", "roll+mu")), "D": line("D, realistic", sim("D", "all_real", "slip+mu"), sim("D", "all_real", "roll+mu"))}
q = sorted(P.values()) + [1.0]; holm = np.maximum.accumulate([min(1, (len(q) - i) * x) for i, x in enumerate(q)]); print(f"   Holm over 8 (the eighth was not run): largest corrected p of the seven {holm[6]:.1e}")
line("C, realistic, against the IMM +mu", C("slip+mu"), C("imm+mu")); line("A, realistic, slip+mu against roll+mu", sim("A", "all_real", "slip+mu"), sim("A", "all_real", "roll+mu"))
print("   other means on C, realistic: " + ", ".join(f"{k} {np.nanmean(C(k)):.1f}" for k in ("gru+1500", "gru", "knet", "res(roll+mu)", "res(slip+mu)", "cv")))
print("\nREAL BALLS 2026"); z = np.load(R / "outputs/real_ball_test/result.npz", allow_pickle=True); m = z["match"].astype(str); E = lambda k, h=1: z["E|" + k][:, h]
line("primary, 0.5 s", E("slip+mu"), E("roll+mu"), m); line("0.2 s", E("slip+mu", 0), E("roll+mu", 0), m); line("without +mu", E("slip"), E("roll"), m); line("after the hit only", z["P|slip+mu"][:, 2], z["P|roll+mu"][:, 2], m); line("against the IMM", E("slip+mu"), E("imm"), m)
print("\nREAL BALLS 2025"); z = np.load(R / "outputs/real_ball_2025/result.npz", allow_pickle=True); print("   kinds of hits:", dict(zip(*np.unique(z["kind"].astype(str), return_counts=True)))); u = z["kind"].astype(str) == "0"; m = z["match"].astype(str)[u]; E = lambda k, h=1: z["E|" + k][u, h]
if u.any(): line("primary, 0.5 s", E("ours"), E("rolling"), m); line("constants of 2026", E("ours (2026)"), E("rolling (2026)"), m); line("extended against rolling with hops", E("extended"), E("rolling + hop"), m); line("extended against ours", E("extended"), E("ours"), m)
print("\nLAST TEST IN SIMULATION (constant slip)"); z = np.load(R / "outputs/constant_slip_test/test/errors.npz", allow_pickle=True); L = lambda k, c="all_real", h=1: z[f"{c}|{k}"][:, h]
line("primary: realistic, 0.5 s, ours against the constant slip", L("ours"), L("constant")); [line(c, L("ours", c), L("constant", c)) for c in ("ideal", "noise", "all_plane", "dropout_silent_noisy")]; line("ours against the filter that forgets", L("ours"), L("forgets")); line("ours against rolling+mu", L("ours"), L("rolling_mu"))
a, b, c = (L(k) for k in ("ours", "constant", "rolling_mu")); ok = ~np.isnan(a + b + c); a, b, c = a[ok], b[ok], c[ok]; i = g.integers(0, len(a), (10000, len(a))); x = (b - a)[i].mean(1) / (c - a)[i].mean(1); print(f"   share of the lead that the constant loses: {100 * (b - a).mean() / (c - a).mean():.0f} % [{np.percentile(100 * x, 2.5):.0f}, {np.percentile(100 * x, 97.5):.0f}]")
print("\nPATH FIT (analysis)"); z = np.load(R / "outputs/review_7/compare_test.npz", allow_pickle=True); print("  ", [(k, z[k].shape) for k in z.files][:12])
print("\nCATCHING, second test"); print("  ", json.dumps(json.loads((R / "outputs/catch_mppi_2/result.json").read_text()))[:1500])
print("\nCATCHING, second test, counted again from the single runs (first closing lifts the ball while it still rolls with at least 0.1 m/s; mean over the three runs of a launch)"); T = {}
for r in ([] if (R / "outputs/catch_mppi_2/set1").exists() else [x.split(",") for x in (R / "outputs/catch_mppi_2/single_runs.csv").read_text().split()[1:]]):   # public copy: the small table of catch_table.py instead of the raw runs
    T.setdefault((r[0], "set" + r[1], int(r[2])), []).append((r[4] == "1" and r[5] == "1" and float(r[6] or 0) >= 0.1, r[4] == "1"))
for s in (R / f"outputs/catch_mppi_2/set{j}" for j in range(1, 8) if (R / "outputs/catch_mppi_2/set1").exists()):   # sets 1 to 7 are the locked test, set 0 was the rehearsal on development launches
    keep = json.loads((s / "count.json").read_text())
    for f in (s / "runs").glob("*.json"):
        d = json.loads(f.read_text())
        for r in d["results"]:
            if r["id"] in keep: T.setdefault((d["method"], s.name, r["id"]), []).append((bool(r["success"]) and r["attempts"] == 1 and (r["speed_first"] or 0) >= 0.1, bool(r["success"])))
print("   runs per launch:", sorted({len(v) for v in T.values()})); K = {n: {k[1:]: np.mean(v, 0) for k, v in T.items() if k[0] == n} for n in sorted({k[0] for k in T})}
for n in K: print(f"   {n:8s} {len(K[n])} launches   lifted while it rolls {100 * np.mean([v[0] for v in K[n].values()]):.1f} %   lifted at all {100 * np.mean([v[1] for v in K[n].values()]):.1f} %")
i = sorted(K["slip+mu"]); d = np.array([K["slip+mu"][k][0] - K["roll+mu"][k][0] for k in i]); lo, hi = boot(d); print(f"   difference {100 * d.mean():+.1f} points [{100 * lo:.1f}, {100 * hi:.1f}], better {(d > 0).sum()}, worse {(d < 0).sum()}, Wilcoxon p {wilcoxon(d, alternative='greater').pvalue:.0e}")
z = np.load(R / "outputs/review_7/compare_test.npz", allow_pickle=True); print("\nPATH FIT against the slip filter, forecasts after the fifth position"); names = [k for k in z.files if k.startswith("2026|after|")]; print("  ", names)
for y in ("2026", "2025"):
    m = z[f"{y}|match"].astype(str); fit = next(k for k in z.files if k.startswith(f"{y}|after|") and "fit" in k); a, b = z[fit], z[f"{y}|after|slip"]; ok = ~np.isnan(a + b); line(f"{y}: {fit.split('|')[-1]}", a[ok], b[ok], m[ok])
