#!/usr/bin/env python3
"""Figures of the paper.  They only read stored results; no filter runs here.
  idea      Fig. 1: what happens at a wall, and the measured speed of the 242 real balls of the locked test
  tests     Fig. 2: slip filter minus rolling filter and minus IMM, all tests (outputs/step8/final_*.json, outputs/real_ball_test/result.json, outputs/real_ball_2025/result.json)
  memory    Fig. 4: forget the spin / learned constant slip / keep the spin (experiments/review_2026-12-25/spinmem, logs/real_ball_2025_memory.log, outputs/review_constant_slip)
  matches   Fig. 3: real balls, match by match: lead against the speed lost while sliding (outputs/real_ball_test, outputs/real_ball_2025)
  hops      Fig. 5: real balls, measured hop against the hop that the speeds on the floor demand (outputs/review_hop_spin)
  factors   Fig. 6: one physical effect at a time (outputs/step3_factors), as in experiments/step_16a_figures.py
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
def scene(ax, x0, title, text, share, v, spin, slip, wall):
    """One ball: v = velocity arrow (length, + = to the wall), spin = +1 clockwise / -1, slip = velocity of the lowest point."""
    ax.plot([x0 - 1.75, x0 + 1.9], [0, 0], color=AXIS, lw=1.2, solid_capstyle="butt"); ax.add_patch(Rectangle((x0 + 1.9, 0), 0.22, 2.9, color=INK2, lw=0)) if wall else None; ax.add_patch(Circle((x0, 1), 1, fc="#f3f3f3", ec=INK2, lw=0.9))
    arrow = lambda p, q, c, lw=1.6, rad=0.0: ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=c, lw=lw, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}", zorder=6))
    arrow((x0, 1), (x0 + v, 1), INK); a = np.radians((150, 30) if spin > 0 else (30, 150)); arrow(tuple(np.array([x0, 1]) + 0.72 * np.array([np.cos(a[0]), np.sin(a[0])])), tuple(np.array([x0, 1]) + 0.72 * np.array([np.cos(a[1]), np.sin(a[1])])), SLIP, 1.6, -0.45 if spin > 0 else 0.45)
    if slip: arrow((x0, 0.05), (x0 + slip, 0.05), ROLL, 2.0)
    ax.text(x0 - 1.75, 3.62, title, fontweight="bold", va="top"); ax.text(x0 - 1.75, -0.42, text, va="top", color=INK2, linespacing=1.25); ax.text(x0, 2.18, share, ha="center", va="bottom")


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
    H = hits(); assert len(H) == 242, len(H); t = np.r_[np.arange(-0.20, -0.03, 0.02), np.arange(0.04, 0.47, 0.02)]; V = np.full((len(H), len(t)), np.nan)
    for i, (p, m) in enumerate(H):
        for j, x in enumerate(t):
            s = (np.abs(p[:, 0] - x) <= 0.028) & ((p[:, 0] > 0.002) if x > 0 else (p[:, 0] < -0.002))
            if s.sum() >= 3: V[i, j] = np.polyfit(p[s, 0], p[s, 1], 1)[0] / m["vn"]
    q = np.nanpercentile(V, [25, 50, 75], axis=0); out, roll = np.median([m["out"] for _, m in H]), np.median([m["roll"] for _, m in H]); lost = np.median([1 - m["roll"] / m["out"] for _, m in H])
    print(f"  242 real hits: speed after the wall {out:.3f}, rolling again {roll:.3f} of the speed before (medians of the fits); lost in between {lost:.3f}; without a law: first 0.1 s {np.median([m['early'] for _, m in H]):.3f}, 0.35 to 0.5 s {np.nanmedian([m['late'] for _, m in H]):.3f}; sliding time {np.median([m['slide'] for _, m in H]):.2f} s; speed to the wall {np.percentile([m['vn'] for _, m in H], [0, 50, 100]) / 1000}")
    fig = plt.figure(figsize=(6.85, 2.3)); a = fig.add_axes((0.0, 0.0, 0.645, 1.0)); b = fig.add_axes((0.762, 0.175, 0.228, 0.70)); a.set(xlim=(-1.95, 14.35), ylim=(-2.35, 3.9)); a.axis("off"); a.set_aspect("equal", anchor="W")
    scene(a, 0.0, "1  Rolls to the wall", "Spin matches velocity:\nthe lowest point is at rest.", "", 1.75, 1, 0, True)
    scene(a, 5.75, "2  Slides away from it", "The velocity is reversed,\nthe spin is not. The lowest\npoint slides.", "", -0.95, 1, -1.7, True)
    scene(a, 11.5, "3  Rolls again", "Friction has reversed the\nspin. The ball is slower.", "", -0.62, -1, 0, False)
    neg, pos = t < 0, t > 0
    for s in (neg, pos): b.fill_between(t[s], q[0][s], q[2][s], color=INK, alpha=0.13, lw=0); b.plot(t[s], q[1][s], color=INK, lw=1.8)
    b.axhline(0, color=INK2, lw=0.6); b.axvline(0, color=INK2, lw=0.6); b.set(xlabel="Time after the hit (s)", ylabel="Share of the speed before the hit", ylim=(-1.25, 0.85), xlim=(-0.21, 0.47)); b.yaxis.labelpad = 3; b.set_title("Speed away from the wall", loc="left"); b.set_yticks([-1, -0.5, 0, 0.5], ["−100 %", "−50 %", "0", "50 %"])
    b.text(-0.012, -0.86, "1", ha="right", fontweight="bold"); b.text(0.075, 0.62, "2", fontweight="bold"); b.text(0.42, 0.42, "3", fontweight="bold"); save(fig, "fig_idea")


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
        put = lambda x, s, **q: ax.text(x, v, s, transform=ax.get_yaxis_transform(), va="center", **q); put(-0.075, name, ha="right"); put(-0.022, tag, ha="right", fontweight="bold"); put(1.03, err); put(1.375, better)
    ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks([]); ax.set_ylim(y[-1] - 0.7, -0.4); ax.set_xlim(-36, 23); ax.spines["left"].set_visible(False); ax.set_xticks(range(-30, 21, 10), [f"{x:+d}".translate(MINUS) if x else "0" for x in range(-30, 21, 10)]); ax.set_xlabel("Difference of the error (mm)\n← slip filter better              slip filter worse →")
    head = dict(transform=ax.get_yaxis_transform(), va="center", fontweight="bold", clip_on=False); ax.text(-0.75, 0.0, "Simulation, 0.5 s ahead", **head); ax.text(-0.75, y[k] + 1.0, "Real balls 2026, 242 wall hits", **head); ax.text(-0.75, y[k2] + 1.0, "Real balls 2025, 281 wall hits", **head); ax.text(1.03, 0.0, "Error (mm)", **head); ax.text(1.375, 0.0, "Better in", **head)
    ax.plot([], [], "o-", color=ROLL, ms=5, label="against the rolling filter"); ax.plot([], [], "D-", color=THIRD, ms=4, label="against the IMM"); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.985), ncol=2, handlelength=1.6, columnspacing=1.4); save(fig, "fig_tests")


# ---------------------------------------------------------------- Fig. 3
def memory():
    S = root / "experiments/review_2026-12-25/spinmem"; N = root / "outputs/review_constant_slip"; z = np.load(S / "cams.npz"); k = np.load(N / "cams.npz"); q = np.load(N / "result.npz"); r = np.load(root / "outputs/real_ball_test/result.npz")
    W = (("roll+mu", ROLL, "Rolls after a bounce", "o"), ("forget", FOURTH, "Slides, forgets the spin", "o"), ("constant", FIFTH, "Slides, learned constant slip", "D"), ("keep", SLIP, "Slides, keeps the spin (ours)", "o")); mean = lambda e: float(np.nanmean(e[:, 1]))
    rows = [(n, {m: mean(k[f"{c}|C"] if m == "constant" else z[f"{c}|C|{m}"]) for m, *_ in W}) for c, n in CAMS] + [("Real balls 2026", {"roll+mu": mean(r["E|roll+mu"]), "forget": mean(np.load(S / "real_forget.npy")), "constant": mean(q["2026|constant"]), "keep": mean(r["E|slip+mu"])})]
    G = [l.split("[")[1].strip(" ]\n").split() for n in ("rolling", "forgets", "ours, tested") for l in (root / "logs/real_ball_2025_memory.log").read_text().splitlines() if l.startswith(f"   {n:14s} [")]; assert len(G) == 3; rows.append(("Real balls 2025", {**{m: float(v[1]) for m, v in zip(("roll+mu", "forget", "keep"), G)}, "constant": mean(q["2025|constant"])}))
    fig, ax = plt.subplots(1, 2, figsize=(6.85, 2.9), gridspec_kw=dict(width_ratios=(1.75, 1))); fig.subplots_adjust(left=0.145, right=0.97, top=0.825, bottom=0.15, wspace=0.40); y = [-i for i in range(5)] + [-5.5, -6.5]
    for (n, e), v in zip(rows, y):
        ax[0].plot([e["keep"], e["roll+mu"]], [v] * 2, color=GRID, lw=3, zorder=2)
        for m, c, l, mark in W: ax[0].plot(e[m], v + (0.27 if m == "constant" else 0), mark, ms=6.5 if mark == "o" else 5, mfc=c, mec="white", mew=1.0 if mark == "o" else 0.6, zorder=5, label=l if n == "Real balls 2026" else None)          # the constant slip a little higher: on the real balls it lies on ours
        print(f"  {n}: " + ", ".join(f"{m} {e[m]:.1f}" for m, *_ in W))
    ax[0].set_yticks(y, [n for n, _ in rows]); ax[0].tick_params(axis="y", labelcolor=INK); ax[0].grid(axis="y", visible=False); ax[0].spines["left"].set_visible(False); ax[0].set_xlabel("Mean error 0.5 s ahead (mm)"); ax[0].set_xlim(35, 97); ax[0].axhline(-4.75, color=AXIS, lw=0.6); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.0, 1.015), ncol=4, handletextpad=0.2, columnspacing=1.0)
    ax[0].set_title("Simulator C with five cameras, and two real events", pad=5); sim = [[json.loads((S / f"numbers/free_{c}_s{j}.json").read_text())["numbers"]["c_t"] for j in range(3)] for c, _ in CAMS]; re = [json.loads((S / f"numbers/real_free_s{j}.json").read_text())["numbers"]["c_t"] for j in range(3)]; re5 = [json.loads((root / f"outputs/real_ball_2025/memory/learns_s{j}.json").read_text())["numbers"]["c_t"] for j in range(3)]
    for q, v in zip(sim + [re, re5], y): ax[1].plot(np.array(q) * 100, [v] * 3, "o", ms=5, mfc="white", mec=SLIP, mew=1.0, zorder=5)
    ax[1].axvline(50, color=INK2, lw=0.8, ls=(0, (3, 2))); ax[1].text(48.5, -2.0, "start of\nthe learning", ha="right", va="center", color=INK2); ax[1].set_yticks(y, []); ax[1].grid(axis="y", visible=False); ax[1].spines["left"].set_visible(False); ax[1].set_xlim(0, 104); ax[1].set_xticks(range(0, 101, 25), [f"{x} %" for x in range(0, 101, 25)]); ax[1].axhline(-4.75, color=AXIS, lw=0.6)
    ax[1].set_title("Learned share of the spin", pad=5); ax[1].set_xlabel("Share that stays after a bounce"); [a.set_ylim(-7.05, 0.6) for a in ax]; print("  learned share, simulator:", np.round(np.ravel(sim), 3), "real:", np.round(re, 3), np.round(re5, 3)); save(fig, "fig_memory")


# ---------------------------------------------------------------- Fig. 5
def hops():
    """Real balls: the hop that was seen against the hop that follows from the speeds along the floor, 2/5 (1 - spin that is left / v).  Small dots: hits; large dots: medians of the matches with 4 hits or more."""
    z = np.load(root / "outputs/review_hop_spin/result.npz", allow_pickle=True); fig, ax = plt.subplots(figsize=(3.3, 2.95)); fig.subplots_adjust(left=0.15, right=0.975, top=0.91, bottom=0.145); hi = 48
    ax.plot([0, hi], [0, hi], color=INK2, lw=0.8, zorder=2); ax.axhline(200 / 7, color=AXIS, lw=0.8, ls=(0, (3, 2)), zorder=2)
    for year, c in ((2026, REST), (2025, "#4a4a4a")):
        h, r, m = 100 * z[f"{year}|hop"], 100 * z[f"{year}|right"], z[f"{year}|match"]; inside = (h >= 0) & (h <= hi) & (r >= 0) & (r <= hi); M = [k for k in np.unique(m) if (m == k).sum() >= 4]; a, b = (np.array([np.median(q[m == k]) for k in M]) for q in (r, h))
        ax.scatter(r[inside], h[inside], s=5, color=c, linewidths=0, alpha=0.45, zorder=3); ax.scatter(a, b, s=42, color=c, edgecolors="white", linewidths=0.9, zorder=5 if year == 2025 else 4); ax.plot([], [], "o", color=c, ms=5, label=f"{year} ({len(h)} hits)"); print(f"   {year}: {len(h)} hits, {(~inside).sum()} outside the picture, {len(M)} match medians")
    ax.set_xlim(0, hi); ax.set_ylim(0, hi); t = range(0, 41, 10); ax.set_xticks(t, [f"{v} %" for v in t]); ax.set_yticks(t, [f"{v} %" for v in t]); ax.set_xlabel("Hop expected from the speeds on the floor"); ax.set_ylabel("Hop seen by the camera"); ax.text(0.7, 200 / 7 + 0.7, "limit of a\nrigid ball", color=INK2, fontsize=7, linespacing=1.05)
    ax.legend(loc="lower center", bbox_to_anchor=(0.47, 0.985), ncol=2, handletextpad=0.2, columnspacing=1.2, borderaxespad=0.1); save(fig, "fig_hops")


# ---------------------------------------------------------------- Fig. 4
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


# ---------------------------------------------------------------- Fig. 5
FACTORS = [("Nothing: rolls from the start, no wall friction", "none"), ("Only: thrown with slip", "only_slip"), ("Only: friction at the walls", "only_wall"), ("Only: small effects", "only_small"), ("Only: spin survives a bounce", "only_memory"),
           ("All, but the spin is lost in a bounce", "no_memory"), ("All, but not thrown with slip", "no_slip"), ("All, but no friction at the walls", "no_wall"), ("All, but no small effects", "no_small"), ("All (simulator B)", "all")]


def factors():
    def best(s, c, f): R = [json.loads(p.read_text()) for p in sorted((root / "outputs/step3_factors" / f"F_{s}_{c}").glob(f"{f}_s*.json"))]; assert len(R) >= 3; return np.array(min(R, key=lambda r: r["train_error"])["test_mm"])[:, 1]
    fig, ax = plt.subplots(1, 2, figsize=(6.85, 2.75), sharex=True, sharey=True); fig.subplots_adjust(left=0.335, right=0.985, top=0.83, bottom=0.185, wspace=0.08); y = np.arange(len(FACTORS))[::-1]
    for a, c, title in zip(ax, ("ideal", "all_real"), ("Ideal camera", "Realistic camera")):
        for k, (n, s) in enumerate(FACTORS):
            m, lo, hi = boot(best(s, c, "slip+mu") - best(s, c, "roll+mu"), 20261223); keeps = s in ("only_memory", "no_slip", "no_wall", "no_small", "all"); a.plot([lo, hi], [y[k]] * 2, color=SLIP if keeps else REST, lw=1.5, solid_capstyle="butt"); dot(a, m, y[k], SLIP if keeps else REST, 5.5)
        a.axvline(0, color=INK2, lw=0.8); a.set_yticks(y, [n for n, _ in FACTORS]); a.tick_params(axis="y", labelcolor=INK); a.grid(axis="y", visible=False); a.spines["left"].set_visible(False); a.set_title(title, pad=4); a.set_xticks(range(-40, 21, 10), [f"{x:+d}".translate(MINUS) if x else "0" for x in range(-40, 21, 10)])
    ax[0].plot([], [], "o-", color=SLIP, ms=5, label="the ball keeps its spin in a bounce"); ax[0].plot([], [], "o-", color=REST, ms=5, label="the bounce resets the spin"); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.995, 1.02), ncol=2, handlelength=1.6)
    fig.text(0.66, 0.045, "Error, slip filter minus rolling filter (mm)      ← slip filter better", ha="center", color=INK2); save(fig, "fig_factors")


if __name__ == "__main__":
    for f in (sys.argv[1].split(",") if len(sys.argv) > 1 else ("idea", "tests", "memory", "matches", "hops", "factors")): dict(idea=idea, tests=tests, memory=memory, matches=matches, hops=hops, factors=factors)[f]()
