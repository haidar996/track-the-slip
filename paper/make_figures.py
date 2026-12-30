#!/usr/bin/env python3
"""Figures of the paper.  They only read stored results; no filter runs here.
  idea      Fig. 1: what happens at a wall, and the measured speed of the real balls of both locked tests (242 and 281 hits)
  tests     Fig. 2: slip filter minus rolling filter and minus IMM, all tests (outputs/step8/final_*.json, outputs/real_ball_test/result.json, outputs/real_ball_2025/result.json)
  matches   Fig. 3: real balls, match by match: lead against the speed lost while sliding (outputs/real_ball_test, outputs/real_ball_2025)
  when      Fig. 4: real balls: one hit with one forecast, and the error against the time at which the forecast is made (outputs/review_6, written by experiments/review_6_2026-12-28/{example,when}.py)
  amount    Fig. 5: the slip that a filter assumes after a bounce, and its error (outputs/all_methods/slip_amount.json)
  hops      Fig. 6: real balls, measured hop against the hop that the speeds on the floor demand (outputs/review_hop_spin)
  factors   Fig. 7: one physical effect at a time (outputs/step3_factors)
Run from ball_estimation/:  python3 -W ignore -B paper/make_figures.py [idea,tests,...]      ->  paper/figures/<name>.pdf and .png"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; OUT = root / "paper" / "figures"
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, Arc
INK, INK2, GRID, AXIS, REST = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b4b4b4"
SLIP, ROLL, THIRD, FOURTH, FIFTH = "#257de0", "#f47230", "#00b894", "#b0368a", "#8a6d00"          # slip filter, rolling filter, IMM, forgets the spin, constant slip: one colour per method (checked for colour blindness in the sets that share a figure)
SPIN, SLIDE = "#6a4ce2", "#ec4647"; EVENT = {2026: REST, 2025: "#4a4a4a"}          # arrows of Fig. 1 (no colour of a method); events are no methods: grey
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
                     "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "legend.frameon": False, "legend.fontsize": 8, "legend.labelcolor": INK2, "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "pdf.fonttype": 42, "savefig.dpi": 200})
CAMS = [("ideal", "Ideal"), ("noise", "Noise"), ("all_real", "Realistic"), ("all_plane", "Realistic, plane"), ("dropout_silent_noisy", "Silent dropouts")]; MINUS = str.maketrans("-", "−")


def save(fig, name): OUT.mkdir(parents=True, exist_ok=True); fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png"); plt.close(fig); print(f"{name}: paper/figures/{name}.png", flush=True)
def dot(ax, x, y, c, ms=6, mark="o", **k): ax.plot(x, y, mark, ms=ms, mfc=k.pop("mfc", c), mec=k.pop("mec", "white"), mew=k.pop("mew", 1.0), zorder=5, **k)
def boot(d, seed=20270110): d = d[np.isfinite(d)]; r = np.random.default_rng(seed); b = d[r.integers(0, len(d), (10000, len(d)))].mean(1); return d.mean(), *np.percentile(b, (2.5, 97.5))          # as in step_15b_final_test.py


def boot_matches(d, m):
    """Mean and 95 % interval of the hits, bootstrap over whole matches: compare() of the real-ball tests."""
    sys.path[:0] = [str(root / "experiments/real_ball"), str(root / "experiments"), str(root)]; import real_test
    r = real_test.compare(d, np.zeros(len(d)) + 0 * d, m); return r["difference"], r["low"], r["high"]


def final(test, cond):
    """0.5 s error (mm) of every method for each launch, networks averaged over their 3 seeds; a missing forecast in a scored launch counts as 1000 mm (rule of the protocol)."""
    J = json.loads((root / f"outputs/step8/final_B_{test}_{cond}.json").read_text()); A = {m: np.array(e, float) for m, e in J["errors"].items()}; scored = np.any([np.isfinite(e).any(0) for e in A.values()], 0)
    for e in A.values(): e[~np.isfinite(e) & scored] = 1000.0
    return {m: e.mean(0)[:, 1] for m, e in A.items()}


# ---------------------------------------------------------------- Fig. 1
def scene(ax, x0, title, text, v, spin, slip, wall, labels=()):
    """One ball: v = velocity arrow (length, + = to the wall), spin = +1 clockwise / -1, slip = velocity of the lowest point; labels = (x, y, text, alignment) relative to the ball."""
    ax.plot([x0 - 1.75, x0 + 1.9], [0, 0], color=AXIS, lw=1.2, solid_capstyle="butt"); ax.add_patch(Rectangle((x0 + 1.9, 0), 0.22, 2.9, color=INK2, lw=0)) if wall else None; ax.add_patch(Circle((x0, 1), 1, fc="#f3f3f3", ec=INK2, lw=0.9))
    arrow = lambda p, q, c, lw=1.6, rad=0.0: ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=c, lw=lw, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}", zorder=6))
    arrow((x0, 1), (x0 + v, 1), INK); a = np.radians((150, 30) if spin > 0 else (30, 150)); arrow(tuple(np.array([x0, 1]) + 0.72 * np.array([np.cos(a[0]), np.sin(a[0])])), tuple(np.array([x0, 1]) + 0.72 * np.array([np.cos(a[1]), np.sin(a[1])])), SPIN, 1.6, -0.45 if spin > 0 else 0.45)
    if slip: arrow((x0, 0.05), (x0 + slip, 0.05), SLIDE, 2.0)
    ax.text(x0 - 1.75, 3.75, title, fontweight="bold", va="top"); ax.text(x0 - 1.75, -0.38, text, va="top", color=INK2, linespacing=1.25)
    for x, y, t, ha in labels: ax.text(x0 + x, y, t, ha=ha, va="center", color=INK2, fontsize=7, zorder=7)


def hits(folder="outputs/real_ball_test", keep=None):
    """Paths of the useful hits of a locked test (242 in 2026): one view per hit, the rule of experiments/real_ball/summary.py (more seen pictures, then the smaller camera number)."""
    H = []
    for f in sorted(glob.glob(str(root / folder / "fits/202?-*.npz"))):
        if keep and Path(f).stem not in keep: continue
        z = np.load(f); M, c = z["M"], {k: j for j, k in enumerate(z["keys"])}
        if not len(M): continue
        U = M[M[:, c["useful"]] == 1]
        for e in np.unique(U[:, c["event"]]):
            v = U[U[:, c["event"]] == e]; seen = np.round(v[:, c["seen_before"]] + v[:, c["seen_after"]], 3); m = v[np.lexsort((v[:, c["cam"]], -seen))[0]]; p = z["path"]; H.append((p[(p[:, 1] == e) & (p[:, 2] == m[c["cam"]])][:, 3:], {k: m[j] for k, j in c.items()}))
    return H


def idea():
    t = np.r_[np.arange(-0.20, -0.03, 0.02), np.arange(0.04, 0.47, 0.02)]; V = []
    for year, H in ((2026, hits()), (2025, hits("outputs/real_ball_2025", json.loads((root / "outputs/real_ball_2025/result.json").read_text())["test_matches"]))):
        assert len(H) == {2026: 242, 2025: 281}[year], len(H); v = np.full((len(H), len(t)), np.nan); med = lambda f: np.median([f(m) for _, m in H])
        for i, (p, m) in enumerate(H):
            for j, x in enumerate(t):
                s = (np.abs(p[:, 0] - x) <= 0.028) & ((p[:, 0] > 0.002) if x > 0 else (p[:, 0] < -0.002))
                if s.sum() >= 3: v[i, j] = 100 * np.polyfit(p[s, 0], p[s, 1], 1)[0] / m["vn"] * np.sign(x)          # speed towards the wall before the hit, away from it afterwards
        V.append(v); print(f"  {len(H)} real hits of {year}: speed after the wall {med(lambda m: m['out']):.3f}, rolling again {med(lambda m: m['roll']):.3f} of the speed before (medians of the fits); lost in between {med(lambda m: 1 - m['roll'] / m['out']):.3f}; without a law: first 0.1 s {med(lambda m: m['early']):.3f}, 0.35 to 0.5 s {np.nanmedian([m['late'] for _, m in H]):.3f}; sliding time {med(lambda m: m['slide']):.2f} s; speed to the wall {np.percentile([m['vn'] for _, m in H], [0, 50, 100]) / 1000}")
    q = np.nanpercentile(np.concatenate(V), [25, 50, 75], axis=0); print("  both events, median (%) at 0.04, 0.06, 0.46 s:", q[1][[9, 10, -1]].round(1))
    fig = plt.figure(figsize=(6.85, 2.3)); a = fig.add_axes((0.0, 0.0, 0.645, 1.0)); b = fig.add_axes((0.735, 0.175, 0.255, 0.70)); a.set(xlim=(-1.85, 14.2), ylim=(-2.2, 3.9)); a.axis("off"); a.set_aspect("equal", anchor="W")
    scene(a, 0.0, "1  Rolls to the wall", "The spin fits the velocity:\nthe lowest point is at rest.", 1.75, 1, 0, True, ((0.0, 2.24, "spin", "center"), (0.10, 0.70, "velocity", "center")))
    scene(a, 5.6, "2  Slides away from it", "The velocity is reversed,\nthe spin is not. The lowest\npoint slides over the floor.", -0.95, 1, -1.7, True, ((-1.95, 0.37, "sliding", "left"),))
    scene(a, 11.2, "3  Rolls again", "Friction has reversed the\nspin. The ball is slower.", -0.62, -1, 0, False)
    for s in (t < 0, t > 0): b.fill_between(t[s], q[0][s], q[2][s], color=INK, alpha=0.13, lw=0); b.plot(t[s], q[1][s], color=INK, lw=1.8, zorder=4)
    top, end = q[1][9], q[1][-1]; b.plot([0.04, 0.42], [top] * 2, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=3)
    for x, u, v in ((0.02, 100, top), (0.42, top, end)): b.add_patch(FancyArrowPatch((x, u), (x, v), arrowstyle="-|>", mutation_scale=7, color=INK2, lw=1.0, shrinkA=0, shrinkB=0, zorder=5))
    for x, y, w, ha in ((0.045, 90, "first loss:\nthe bounce", "left"), (0.455, 67, "second loss:\nthe slide", "right")): b.text(x, y, w, fontsize=7, linespacing=1.15, color=INK2, va="center", ha=ha)
    for x, y, w in ((-0.12, 113, "1"), (0.085, 38, "2"), (0.42, 19, "3")): b.text(x, y, w, ha="center", va="center", fontweight="bold")
    b.axvline(0, color=INK2, lw=0.6); b.set(xlabel="Time after the hit (s)", ylabel="Share of the speed before the hit", ylim=(0, 125), xlim=(-0.21, 0.47)); b.yaxis.labelpad = 3; b.set_title("Speed to and from the wall", loc="left"); b.set_xticks((-0.2, 0, 0.2, 0.4), ("−0.2", "0", "0.2", "0.4")); b.set_yticks((0, 25, 50, 75, 100), [f"{v} %" if v else "0" for v in (0, 25, 50, 75, 100)]); save(fig, "fig_idea")


# ---------------------------------------------------------------- Fig. 2
def tests():
    R = json.loads((root / "outputs/real_ball_test/result.json").read_text()); S = json.loads((root / "outputs/step8/final_stats.json").read_text()); rows = []
    for name, test, cond, ref, locked in (("C, realistic camera", "C", "all_real", "roll+mu", S["primary"]), ("C, ideal camera", "C", "ideal", "roll+mu+E", S["secondary"]["C, ideal"]), ("C, noise", "C", "noise", "roll+mu", S["secondary"]["C, noise"]), ("C, realistic, plane", "C", "all_plane", "roll+mu", S["secondary"]["C, all_plane"]),
                                          ("C, silent dropouts", "C", "dropout_silent_noisy", "roll", S["secondary"]["C, dropout_silent_noisy"]), ("B, realistic camera", "B", "all_real", "roll+mu", S["secondary"]["B, all_real"]), ("D, realistic camera", "D", "all_real", "roll+mu", S["secondary"]["D, all_real"]), ("A, realistic (balls never slide)", "A", "all_real", "roll+mu", None)):
        E = final(test, cond); d = E["slip+mu"] - E[ref]; m, lo, hi = boot(d); x = boot(E["slip+mu"] - E["imm+mu"]); f = np.isfinite(d)
        if locked: assert abs(m - locked["mean"]) < 1e-9 and abs(lo - locked["lo"]) < 1e-9 and abs(hi - locked["hi"]) < 1e-9 and (d[f] < 0).sum() == locked["better"], name          # the figure shows the locked numbers
        rows.append((name, (m, lo, hi), x, f"{np.nanmean(E[ref]):.1f} → {np.nanmean(E['slip+mu']):.1f}", f"{(d[f] < 0).sum()} of {f.sum()}", "P" if name == "C, realistic camera" else "S" if locked else "")); print(f"  {name}: {m:+.1f} [{lo:+.1f}, {hi:+.1f}], IMM {x[0]:+.1f} [{x[1]:+.1f}, {x[2]:+.1f}]")
    k = len(rows); L = R["also"]; g = lambda r: (r["difference"], r["low"], r["high"])
    for name, key, tag in (("0.5 s ahead", "0.5 s ahead", "P"), ("0.2 s ahead", "0.2 s ahead", "S"), ("1.0 s ahead", "1.0 s ahead", ""), ("Forecast made after the hit", "0.5 s ahead, after the hit", "S"), ("Hit between now and the target", "0.5 s ahead, over the hit", ""), ("Hit comes after the target", "0.5 s ahead, hit comes later", "")):
        r, i = L[f"{key}: slip+mu against roll+mu"], L[f"{key}: slip+mu against imm"]; rows.append((name, g(r), g(i), f"{r['b']:.1f} → {r['a']:.1f}", f"{r['hits_better']} of {r['hits']}", tag)); print(f"  real, {name}: {r['difference']:+.1f}, IMM {i['difference']:+.1f}")
    w = re.search(r"slip\+mu against roll\+mu, 0\.5 s: (\S+) mm \[(\S+), (\S+)\], better in (\d+) of (\d+)", X6 := (root / "logs/review_sliding_hits_new.log").read_text().split("\n\n")[1]).groups(); e6 = [re.search(rf"^   {n}\s+\S+\s+(\S+)", X6, re.M).group(1) for n in ("roll\\+mu", "slip\\+mu")]; rows.append(("61 more hits, ball still slides", tuple(map(float, w[:3])), None, " → ".join(e6), f"{w[3]} of {w[4]}", ""))          # review_2026-12-25/sliding_hits.py new
    k2 = len(rows); Q = json.loads((root / "outputs/real_ball_2025/result.json").read_text()); X = Q["also"]                                                    # second event; IMM: analysis after the test (experiments/real_ball_2025/fair25.py)
    e5 = np.load(root / "outputs/real_ball_2025/fair/errors.npz"); from_log = lambda j: boot_matches(e5["ours"][:, j] - e5["IMM+mu"][:, j], e5["match"])
    for name, r, tag in (("0.5 s ahead", Q["primary"], "P"), ("0.2 s ahead", X["0.2 s ahead: ours against rolling"], ""), ("1.0 s ahead", X["1.0 s ahead: ours against rolling"], ""), ("With the constants of 2026", Q["secondary"]["3 ours against rolling, numbers of 2026"], "S")):
        rows.append((name, g(r), {"0.5 s ahead": from_log(1), "0.2 s ahead": from_log(0), "1.0 s ahead": from_log(2)}.get(name), f"{r['b']:.1f} → {r['a']:.1f}", f"{r['hits_better']} of {r['hits']}", tag)); print(f"  2025, {name}: {r['difference']:+.1f}")
    y = [-(i + 1.0) for i in range(k)] + [-(i + 2.9) for i in range(k, k2)] + [-(i + 4.8) for i in range(k2, len(rows))]; fig, ax = plt.subplots(figsize=(6.85, 5.0)); fig.subplots_adjust(left=0.315, right=0.735, top=0.945, bottom=0.095)
    for (name, a, b, err, better, tag), v in zip(rows, y):
        for (z, c, o, mark) in ((a, ROLL, 0.2, "o"), (b, THIRD, -0.2, "D")):
            if z: ax.plot(z[1:], [v + o] * 2, color=c, lw=1.5, solid_capstyle="butt", zorder=4); dot(ax, z[0], v + o, c, 5 if mark == "o" else 4.3, mark, mew=0.5)
        main = dict(fontweight="bold") if tag == "P" else {}; put = lambda x, s, **q: ax.text(x, v, s, transform=ax.get_yaxis_transform(), va="center", **q); put(-0.075, name, ha="right", **main); put(-0.022, tag, ha="right", fontweight="bold"); put(1.03, err, **main); put(1.375, better, **main)
        if tag == "P": ax.add_patch(Rectangle((-0.75, v - 0.47), 2.40, 0.94, transform=ax.get_yaxis_transform(), color="#f0f0f0", lw=0, zorder=0, clip_on=False))          # the primary tests stand out
    ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks([]); ax.set_ylim(y[-1] - 0.7, -0.4); ax.set_xlim(-36, 23); ax.spines["left"].set_visible(False); ax.set_xticks(range(-30, 21, 10), [f"{x:+d}".translate(MINUS) if x else "0" for x in range(-30, 21, 10)]); ax.set_xlabel("Difference of the error (mm)\n← slip filter better              slip filter worse →")
    head = dict(transform=ax.get_yaxis_transform(), va="center", fontweight="bold", clip_on=False); ax.text(-0.75, 0.0, "Simulation, 0.5 s ahead", **head); ax.text(-0.75, y[k] + 1.0, "Real balls 2026, 242 wall hits", **head); ax.text(-0.75, y[k2] + 1.0, "Real balls 2025, 281 wall hits", **head); ax.text(1.03, 0.0, "Error (mm)", **head); ax.text(1.375, 0.0, "Better in", **head)
    ax.plot([], [], "o-", color=ROLL, ms=5, label="against the rolling filter"); ax.plot([], [], "D-", color=THIRD, ms=4, label="against the IMM"); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.985), ncol=2, handlelength=1.6, columnspacing=1.4); save(fig, "fig_tests")


# ---------------------------------------------------------------- Fig. 5
def amount():
    """Slip that a filter assumes right after a bounce against its error; grey: the slip that the balls really had (outputs/all_methods/slip_amount.json, written by experiments/all_methods_2026-12-29/slip_amount.py).
    Line: the filter with a constant slip, forced to 12 values (outputs/slip_sweep/result.json, written by experiments/slip_sweep_2026-12-29/sweep.py)."""
    from matplotlib.patheffects import withStroke; J, SW = (json.loads((root / f).read_text()) for f in ("outputs/all_methods/slip_amount.json", "outputs/slip_sweep/result.json"))
    fig, ax = plt.subplots(1, 3, figsize=(6.85, 2.55), sharey=True, gridspec_kw=dict(width_ratios=(2.13, 3.33, 3.33))); fig.subplots_adjust(left=0.066, right=0.995, top=0.81, bottom=0.16, wspace=0.06); halo = [withStroke(linewidth=2.2, foreground="white")]
    W = (("rolling", ROLL, "o", 7, "rolling filter"), ("forgets", FOURTH, "s", 6, "forgets the spin"), ("constant", FIFTH, "D", 6, "constant slip, learned"), ("ours", SLIP, "o", 7, "slip from the spin (ours)"))
    WHERE = {("C", "forgets"): (-7, 0), ("C", "constant"): (0, 9), ("C", "ours"): (-7, 0), ("2026", "rolling"): (8, 6), ("2026", "forgets"): (7, 7), ("2026", "constant"): (-6, -10), ("2026", "ours"): (6, -10), ("2025", "rolling"): (8, 5), ("2025", "forgets"): (8, 0), ("2025", "constant"): (6, -10), ("2025", "ours"): (-5, -10)}          # place of the number, points from the mark
    for a, k, title, end in zip(ax, ("C", "2026", "2025"), ("Simulator C (locked test)", "Real balls, RoboCup 2026", "Real balls, RoboCup 2025"), (1.95, 3.15, 3.15)):
        o = J[k]; a.axvspan(o["balls"][0], o["balls"][2], color="#ececec", lw=0, zorder=0); a.axvline(o["balls"][1], color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1); a.text(o["balls"][1], 103.3, "slip of the balls", ha="center", va="top", fontsize=7, color=INK2, path_effects=halo, zorder=6); base = o["filters"]["ours"]["mean"]
        if k in SW:                                      # band: 95 % interval of the difference to the same filter with the learned constant
            q = SW[k]["all"]; x = SW[k]["slip"]; a.fill_between(x, [q["learned"] + d["low"] for d in q["against_learned"]], [q["learned"] + d["high"] for d in q["against_learned"]], color=FIFTH, alpha=0.16, lw=0, zorder=2); a.plot(x, q["mean"], "-o", color=FIFTH, lw=1.1, ms=2.8, mew=0, zorder=3)
        if k == "2026": a.annotate("one forecast,\nsee text", (0.97, 95.2), xytext=(-5, 0), textcoords="offset points", ha="right", va="center", fontsize=7, color=INK2, linespacing=1.05, path_effects=halo, zorder=6)
        for m, c, mark, ms, _ in W:
            f = o["filters"][m]; d = f["difference"]; dx, dy = WHERE.get((k, m), (7, 0))
            if m != "ours": a.plot([f["slip"]] * 2, [base + d[1], base + d[2]], color=c, lw=1.6, zorder=4)
            dot(a, f["slip"], f["mean"], c, ms, mark, mew=0.9); a.annotate(f"{f['mean']:.1f}", (f["slip"], f["mean"]), xytext=(dx, dy), textcoords="offset points", ha="left" if dx > 0 else "right" if dx < -4 else "center", va="center", fontsize=7.5, color=INK, path_effects=halo, zorder=7)
        a.set_title(title, pad=5); a.set(xlim=(-0.18, end), ylim=(42, 105)); t = np.arange(0, end, 0.5); a.set_xticks(t, [f"{v:g}" for v in t]); a.set_yticks(range(50, 101, 10)); print("  ", k, {m: (round(f["slip"], 2), round(f["mean"], 1)) for m, f in o["filters"].items()})
    fig.text(0.53, 0.025, "Slip away from the wall right after the bounce (multiple of the new speed)", ha="center", va="bottom", color=INK2); ax[0].set_ylabel("Mean error 0.5 s ahead (mm)"); ax[0].yaxis.labelpad = 3
    L = [plt.Line2D([], [], ls="", marker=k, ms=5.5, mfc=c, mec="white", mew=0.7, label=l) for _, c, k, _, l in W]; L.insert(3, plt.Line2D([], [], ls="-", marker="o", ms=2.8, mew=0, lw=1.1, color=FIFTH, label="constant slip, fixed")); fig.legend(handles=L, loc="upper left", bbox_to_anchor=(0.045, 1.02), ncol=5, handletextpad=0.35, columnspacing=1.25, handlelength=1.5); save(fig, "fig_amount")


# ---------------------------------------------------------------- Fig. 6
def hops():
    """Real balls: the hop that was seen against the hop that follows from the speeds along the floor, 2/5 (1 - spin that is left / v).  Small dots: hits; large dots: medians of the matches with 4 hits or more."""
    z = np.load(root / "outputs/review_hop_spin/result.npz", allow_pickle=True); fig, ax = plt.subplots(figsize=(3.3, 2.95)); fig.subplots_adjust(left=0.15, right=0.975, top=0.91, bottom=0.145); hi = 48
    ax.plot([0, hi], [0, hi], color=INK2, lw=0.8, zorder=2); ax.axhline(200 / 7, color=AXIS, lw=0.8, ls=(0, (3, 2)), zorder=2)
    for year, c in EVENT.items():
        h, r, m = 100 * z[f"{year}|hop"], 100 * z[f"{year}|right"], z[f"{year}|match"]; inside = (h >= 0) & (h <= hi) & (r >= 0) & (r <= hi); M = [k for k in np.unique(m) if (m == k).sum() >= 4]; a, b = (np.array([np.median(q[m == k]) for k in M]) for q in (r, h))
        ax.scatter(r[inside], h[inside], s=5, color=c, linewidths=0, alpha=0.45, zorder=3); ax.scatter(a, b, s=42, color=c, edgecolors="white", linewidths=0.9, zorder=5 if year == 2025 else 4); ax.plot([], [], "o", color=c, ms=5, label=f"{year} ({len(h)} hits)"); print(f"   {year}: {len(h)} hits, {(~inside).sum()} outside the picture, {len(M)} match medians")
    ax.set_xlim(0, hi); ax.set_ylim(0, hi); t = range(0, 41, 10); ax.set_xticks(t, [f"{v} %" for v in t]); ax.set_yticks(t, [f"{v} %" for v in t]); ax.set_xlabel("Hop expected from the speeds on the floor"); ax.set_ylabel("Hop seen by the camera"); ax.text(0.7, 200 / 7 + 0.7, "limit of a\nrigid ball", color=INK2, fontsize=7, linespacing=1.05)
    ax.legend(loc="lower center", bbox_to_anchor=(0.47, 0.985), ncol=2, handletextpad=0.2, columnspacing=1.2, borderaxespad=0.1); save(fig, "fig_hops")


# ---------------------------------------------------------------- Fig. 3
def matches():
    """Every match is one dot.  Across: the speed that the ball loses while it slides after the bounce (median of the hits; law fitted to the pictures by the reading program, no filter).  Up: slip filter minus rolling filter."""
    a, b = np.load(root / "outputs/real_ball_test/result.npz"), np.load(root / "outputs/real_ball_2025/result.npz", allow_pickle=True); u = b["kind"] == 0; T = json.loads((root / "outputs/real_ball_2025/result.json").read_text())["test_matches"]
    fig, ax = plt.subplots(figsize=(3.3, 2.75)); fig.subplots_adjust(left=0.15, right=0.975, top=0.9, bottom=0.155); out = {}
    for year, H, m, d, c in ((2026, hits(), a["match"], a["E|slip+mu"][:, 1] - a["E|roll+mu"][:, 1], REST), (2025, hits("outputs/real_ball_2025", T), b["match"][u], (b["E|ours"] - b["E|rolling"])[u, 1], "#4a4a4a")):          # events are no methods: grey, not a colour of a filter
        loss = 100 * np.array([h["out"] - h["roll"] for _, h in H]); speed = np.array([h["vn"] for _, h in H]) / 1000; assert np.allclose(speed, a["speed"] if year == 2026 else b["speed"][u])          # the same hits in the same order as in the stored results
        M = np.unique(m); x, y, n = (np.array([f(m == k) for k in M]) for f in (lambda s: np.median(loss[s]), lambda s: np.nanmean(d[s]), lambda s: int((s & np.isfinite(d)).sum()))); out[year] = np.c_[x, y]
        ax.scatter(x, y, s=5.5 * n, color=c, edgecolors="white", linewidths=0.8, zorder=4, alpha=0.9); ax.plot([], [], "o", color=c, ms=5, label=f"{year} ({len(M)} matches)"); print("  ", year, [(round(float(i)), round(float(j), 1), int(k)) for i, j, k in zip(x, y, n)])
    ax.axhline(0, color=INK2, lw=0.8); ax.set_xlim(11, 41); ax.set_ylim(-60, 5); ax.set_xticks((15, 20, 25, 30, 35, 40), [f"{v} %" for v in (15, 20, 25, 30, 35, 40)]); ax.set_yticks(range(-60, 1, 10), [str(v).translate(MINUS) for v in range(-60, 1, 10)]); ax.set_xlabel("Speed lost while sliding after the bounce"); ax.set_ylabel("Error, slip minus rolling filter (mm)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.47, 0.985), ncol=2, handletextpad=0.2, columnspacing=1.2, borderaxespad=0.1); save(fig, "fig_matches"); return out


# ---------------------------------------------------------------- Fig. 4
def when():
    """Left: one real hit (chosen by a rule fixed before looking: the median gain) and one forecast of both filters.  Middle and right: mean error 0.5 s ahead against the time at which the forecast is made, windows of 0.1 s."""
    z = np.load(root / "outputs/review_6/example.npz"); fig, ax = plt.subplots(1, 3, figsize=(6.85, 2.5), gridspec_kw=dict(width_ratios=(1.0, 1.12, 1.12))); fig.subplots_adjust(left=0.062, right=0.995, top=0.80, bottom=0.165, wspace=0.30); a = ax[0]; box = ax[2].get_position(); ax[2].set_position([box.x0 - 0.035, box.y0, box.width + 0.035, box.height]); box = ax[1].get_position(); ax[1].set_position([box.x0, box.y0, box.width + 0.0175, box.height])
    t, y, s0, h = z["t"], z["away"], float(z["start"]), z["ahead"]; k = t <= s0 + 0.5 + 0.004; a.plot(t[k], y[k], "o", ms=2.3, mfc=INK, mec="none", zorder=3)
    for n, c, e in (("rolling", ROLL, z["error"][0]), ("slip", SLIP, z["error"][1])): a.plot(s0 + h, z[n][:, 0], color=c, lw=1.8, zorder=4); dot(a, s0 + h[-1], z[n][-1, 0], c, 6); a.text(s0 + h[-1] + 0.035, z[n][-1, 0], f"{e:.0f} mm", va="center", color=INK2, fontsize=7)
    a.plot(t[k][-1], y[k][-1], "o", ms=6, mfc="white", mec=INK, mew=1.2, zorder=5); a.axvline(s0, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=2); a.text(s0 + 0.02, 0.715, "forecast\nmade here", fontsize=7, color=INK2, va="top", linespacing=1.15)
    a.set(xlim=(-0.47, 0.96), ylim=(-0.02, 0.73), xlabel="Time after the hit (s)", ylabel="Distance from the wall (m)"); a.set_xticks((-0.4, 0, 0.4, 0.8), ("−0.4", "0", "0.4", "0.8")); a.set_yticks((0, 0.2, 0.4, 0.6)); a.set_title("One hit (median gain)", pad=5); a.yaxis.labelpad = 3
    for a, year in zip(ax[1:], (2026, 2025)):
        w = np.load(root / f"outputs/review_6/when_{year}.npz")["when"]; x = w[:, 0]; a.axvspan(-0.5, 0, color="#f3f3f3", lw=0, zorder=0)
        for j, c, mark, ms, lw in ((2, ROLL, "o", 5, 1.6), (3, FIFTH, "D", 4.2, 1.0), (4, SLIP, "o", 5, 1.6)):
            a.plot(x, w[:, j], color=c, lw=lw, zorder=3 + (j == 4))
            for r in w: clear = r[6] > 0 or r[7] < 0; dot(a, r[0], r[j], c, ms, mark, **(dict(mew=0.7) if j != 4 or clear else dict(mfc="white", mec=c, mew=1.1)))          # open circle: the 95 % interval of slip minus rolling includes zero
        a.set(xlim=(-0.93, 0.53), ylim=(0, 190), xlabel="Time of the forecast after the hit (s)"); a.set_xticks((-0.8, -0.4, 0, 0.4), ("−0.8", "−0.4", "0", "0.4")); a.set_yticks(range(0, 151, 50)); a.set_title(f"RoboCup {year}", pad=5)
        for u, q in ((-0.715, "hit after\nthe target"), (-0.25, "hit in\nbetween"), (0.265, "hit is\npast")): a.text(u, 187, q, ha="center", va="top", fontsize=7, color=INK2, linespacing=1.1)
        print(f"  {year}: largest gain {w[np.argmin(w[:, 5]), 5]:+.1f} mm for forecasts made {w[np.argmin(w[:, 5]), 0]:.2f} s after the hit; interval of the difference includes zero in the windows", [round(float(r[0]), 2) for r in w if r[6] <= 0 <= r[7]])
    ax[1].set_ylabel("Mean error 0.5 s ahead (mm)"); ax[1].yaxis.labelpad = 3; ax[2].set_yticks(range(0, 151, 50), [""] * 4)
    L = [plt.Line2D([], [], ls="", marker="o", ms=3, mfc=INK, mec="none", label="measured ball"), *(plt.Line2D([], [], color=c, marker=m, ms=ms, mec="white", mew=0.7, lw=1.6, label=l) for c, m, ms, l in ((ROLL, "o", 5.5, "rolling filter"), (FIFTH, "D", 4.5, "constant slip"), (SLIP, "o", 5.5, "slip filter (ours)")))]
    fig.legend(handles=L, loc="upper left", bbox_to_anchor=(0.05, 1.02), ncol=4, handlelength=1.8, handletextpad=0.5, columnspacing=1.6); save(fig, "fig_when")


# ---------------------------------------------------------------- Fig. 7
FACTORS = [("The ball keeps its spin in a bounce", None), ("no other effect", "only_memory"), ("all effects (simulator B)", "all"), ("all, but not thrown with slip", "no_slip"), ("all, but no friction at the walls", "no_wall"), ("all, but no small effects", "no_small"),
           ("The bounce resets the spin", None), ("no other effect", "none"), ("all other effects", "no_memory"), ("only thrown with slip", "only_slip"), ("only friction at the walls", "only_wall"), ("only small effects", "only_small")]


def factors():
    def best(s, c, f): R = [json.loads(p.read_text()) for p in sorted((root / "outputs/step3_factors" / f"F_{s}_{c}").glob(f"{f}_s*.json"))]; assert len(R) >= 3; return np.array(min(R, key=lambda r: r["train_error"])["test_mm"])[:, 1]
    fig, ax = plt.subplots(1, 2, figsize=(6.85, 2.75), sharex=True, sharey=True); fig.subplots_adjust(left=0.285, right=0.985, top=0.915, bottom=0.155, wspace=0.08); y, v = [], 0.0
    for n, s in FACTORS: v -= 1.0 + 0.45 * (s is None and v < 0); y.append(v)
    for a, c, title in zip(ax, ("ideal", "all_real"), ("Ideal camera", "Realistic camera")):
        keeps = False
        for (n, s), u in zip(FACTORS, y):
            if s is None: keeps = not keeps; continue
            m, lo, hi = boot(best(s, c, "slip+mu") - best(s, c, "roll+mu"), 20261223); assert (hi < 0) if keeps else (lo > 0), (s, c); a.plot([lo, hi], [u] * 2, color=SLIP if keeps else INK2, lw=1.5, solid_capstyle="butt"); dot(a, m, u, SLIP if keeps else INK2, 5.5)
        a.axvline(0, color=INK2, lw=0.8); a.set_yticks([u for (n, s), u in zip(FACTORS, y) if s], [n for n, s in FACTORS if s]); a.tick_params(axis="y", labelcolor=INK); a.grid(axis="y", visible=False); a.spines["left"].set_visible(False); a.set_title(title, pad=4); a.set_xticks(range(-40, 21, 10), [f"{x:+d}".translate(MINUS) if x else "0" for x in range(-40, 21, 10)]); a.set_ylim(y[-1] - 0.6, -0.45)
    [ax[0].text(-0.83, u, n, transform=ax[0].get_yaxis_transform(), va="center", fontweight="bold") for (n, s), u in zip(FACTORS, y) if s is None]
    fig.text(0.635, 0.02, "Error, slip filter minus rolling filter (mm)      ← slip filter better", ha="center", color=INK2); save(fig, "fig_factors")


if __name__ == "__main__":
    for f in (sys.argv[1].split(",") if len(sys.argv) > 1 else ("idea", "tests", "matches", "when", "amount", "hops", "factors")): dict(idea=idea, tests=tests, matches=matches, when=when, amount=amount, hops=hops, factors=factors)[f]()
