#!/usr/bin/env python3
"""Step 9 (preparation): figures of the paper from stored results.  Today they show the DEVELOPMENT launches; after the final test the same script reads the new files.

  bounce     ball speed after a wall bounce: simulator C against the two motion laws, all from the same true state before the bounce
  errors     0.5 s error of all methods, learned on B, tested on C and D (all_real)
  where      0.5 s error of the rolling and the slip filter, split by what the ball does
  factors    slip filter minus rolling filter when single physics factors are switched on or off (step_12b_one_factor.py)
  launches   error against the number of training launches (step_12c_few_launches.py)
  catch      share of moving balls that the arm lifts, per method and against the forecast error
Whiskers are always 95 % bootstrap intervals over launches.  When methods are compared, they belong to the paired difference to the slip filter.
  python3 experiments/step_16a_figures.py [bounce,errors,...]        -> docs/figures/<name>.pdf and .png"""
import ctypes, json, math, sys, warnings
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
ARGS, sys.argv = sys.argv[1:], sys.argv[:1]; warnings.filterwarnings("ignore", message="Mean of empty slice")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from step_10c_table import boot
OUT = root / "docs" / "figures"; CACHE = root / "outputs" / "step16"
INK, INK2, GRID, AXIS, REST = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b4b4b4"
SLIP, ROLL, THIRD, FOURTH = "#257de0", "#f47230", "#00b894", "#f2a600"                         # a method keeps its colour in all figures (order checked for colour blindness)
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
                     "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
                     "axes.spines.right": False, "text.color": INK, "legend.frameon": False, "legend.fontsize": 8, "legend.labelcolor": INK2, "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "pdf.fonttype": 42, "savefig.dpi": 220})


def save(fig, name): OUT.mkdir(parents=True, exist_ok=True); fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png"); plt.close(fig); print(f"{name}: docs/figures/{name}.png", flush=True)
def dot(ax, x, y, c, **k): ax.plot(x, y, "o", ms=6, mfc=c, mec="white", mew=1.0, zorder=5, **k)


def bounce():
    """Rule for the launch (no picking by hand): development-test launches of C with a wall bounce and no other bounce from 0.15 s before to 0.8 s after it;
    the one with the median speed towards the wall.  The laws use the numbers learned on B, but the true rolling deceleration of the launch, because the filters
    adapt to it before the bounce.  The steps in the true speed are small hops: friction acts only while the ball touches the floor."""
    import step_12a_explain as X
    K, L, RAD = X.K, X.L, X.RAD; C = []
    for i in L.SPLIT["test"]:
        r = np.load(root / "outputs/raw_60hz_c_dev" / f"launch_{i:04d}.npz"); T = r["t_phys"]
        for j, b in enumerate(r["bounces"]):
            t = float(b[0]); others = [float(x[0]) for n, x in enumerate(r["bounces"]) if n != j]; p = [np.interp(t, T, r["pos"][:, a]) for a in (0, 1)]
            if max(map(abs, p)) < 1.1 or any(t - 0.15 < o < t + 0.8 for o in others) or t < 0.2 or t + 0.8 > T[-1]: continue
            v = np.array([np.interp(t - 0.01, T, r["vel"][:, a]) for a in (0, 1)]); C.append((float(np.abs(v)[int(np.argmax(np.abs(p)))]), i, t))
    C.sort(); v, i, t0 = C[len(C) // 2]; r = np.load(root / "outputs/raw_60hz_c_dev" / f"launch_{i:04d}.npz"); T = r["t_phys"]; ts = t0 - 0.05; h = np.arange(0, 86) * 0.01; at = lambda x, t: np.stack([np.interp(t, T, x[:, a]) for a in range(x.shape[1])], -1)
    P, V, W = at(r["pos"], ts), at(r["vel"], ts), RAD * at(r["spin"], ts); true_p, true_v = at(r["pos"], ts + h), np.hypot(*at(r["vel"], ts + h).T); print(f"  launch {i}, bounce at {t0:.2f} s, {v:.2f} m/s towards the wall ({len(C)} bounces to choose from)")
    fig, ax = plt.subplots(1, 2, figsize=(6.85, 2.45), layout="constrained")
    far = np.abs(h - 0.05) > 0.012; ax[0].plot((h - 0.05)[far], true_v[far], color=INK, lw=1.2, label="Ball (MuJoCo contact)", zorder=4)                  # without the moment of contact, in which the ball turns around
    for name, f, c in (("Slip law", "slip+mu", SLIP), ("Rolling law", "roll+mu", ROLL)):
        q = dict(X.R.pick("B", "ideal", f)["numbers"], a0=float(r["phys_a0"])); th = K._th(q); S = np.array([*P, *V, *W, math.log(q["a0"]), 0.0]); O = [S.copy()]
        for _ in h[1:]: K._core.slipkf_move(K._p(S), ctypes.c_double(0.01), 10, K._p(th), K._p(L.GEO), int(f == "slip+mu")); O.append(S.copy())
        O = np.array(O); ax[0].plot(h - 0.05, np.hypot(O[:, 2], O[:, 3]), color=c, label=name); e = 1000 * np.hypot(*(O[:, :2] - true_p).T); ax[1].plot(h - 0.05, e, color=c, label=name); ax[1].annotate(f"{name}: {e[55]:.0f} mm", (0.5, e[55]), xytext=(-4, 7), textcoords="offset points", ha="right", color=INK); dot(ax[1], 0.5, e[55], c)
    ax[0].set(title="Speed of the ball", ylabel="m/s", xlabel="Time after the bounce (s)", ylim=(0, None), xlim=(-0.05, 0.8)); ax[1].set(title="Position error of the forecast", ylabel="mm", xlabel="Time after the bounce (s)", ylim=(0, None), xlim=(-0.05, 0.8)); ax[0].legend(loc="upper right"); save(fig, "fig_bounce")


ROWS = [("Slip filter (ours)", "slip+mu"), ("Slip filter + network", "res(slip+mu)"), ("Rolling filter + network", "res(roll+mu)"), ("Rolling filter", "roll+mu"), ("IMM (roll / slide)", "imm+mu"), ("KalmanNet", "knet"), ("GRU, 1500 more launches", "gru+1500"), ("GRU", "gru")]


def bars(ax, val, lo, hi, rows, fmt="{:.0f}", pad=None):
    """Horizontal bars; whisker = interval of the paired difference to the slip filter, drawn around the end of the bar."""
    y = np.arange(len(rows))[::-1]; top = np.nanmax([*val, *[h for h in hi if h is not None]]); pad = pad or 0.02 * top
    for k, (name, m) in enumerate(rows):
        ax.barh(y[k], val[k], height=0.62, color={"slip+mu": SLIP, "roll+mu": ROLL}.get(m, REST), lw=0); end = val[k]
        if lo[k] is not None: ax.plot([lo[k], hi[k]], [y[k]] * 2, color=INK, lw=1.0, solid_capstyle="butt"); end = max(end, hi[k])
        ax.text(end + pad, y[k], fmt.format(val[k]), va="center", ha="left")
    ax.set_yticks(y, [r[0] for r in rows]); ax.tick_params(axis="y", labelcolor=INK); ax.grid(axis="y", visible=False); ax.spines["bottom"].set_visible(False); ax.set_xlim(0, 1.13 * top)


def errors():
    fig, ax = plt.subplots(1, 2, figsize=(6.85, 2.6), layout="constrained", sharey=True)
    for a, te, title in zip(ax, "CD", ("Simulator C (MuJoCo contact)", "Simulator D (pooltool)")):
        q = json.loads((root / f"outputs/step4/B_{te}_test.json").read_text())["conditions"]["all_real"]; E = {m: np.nanmean(np.array(q[m], float), 0)[:, 1] for _, m in ROWS}; val = [np.nanmean(E[m]) for _, m in ROWS]; b = [None if m == "slip+mu" else boot(E[m] - E["slip+mu"]) for _, m in ROWS]
        bars(a, val, [None if x is None else val[0] + x[1] for x in b], [None if x is None else val[0] + x[2] for x in b], ROWS); a.set_title(f"{title}, {int(np.isfinite(E['slip+mu']).sum())} launches"); a.set_xlabel("Error 0.5 s ahead (mm)"); print(f"  {te}: constant velocity {np.nanmean(np.array(q['cv'], float)[0][:, 1]):.0f} mm (not drawn)")
    save(fig, "fig_errors")


def where():
    import step_12a_explain as X
    rec, raw, D, l, t, ta = X.load("all_real"); ok = D["ok"][:, 1] > 0; _, u = X.truth(raw, l, ta); n, _ = X.ahead(raw, l, ta); slide = np.hypot(*u.T) > X.SLIDE; g = np.random.default_rng(1); pick = g.integers(0, len(rec), (4000, len(rec)))
    E = {f: 1000 * np.hypot(*(X.R.trace(X.R.pick("B", "all_real", f)["numbers"], X.L.FILTERS[f][0], rec, D)[1][:, 1] - D["tg"][:, 1]).T) for f in ("roll+mu", "slip+mu")}
    G = (("Rolls,\nno bounce ahead", ~slide & (n == 0)), ("Rolls,\nbounce ahead", ~slide & (n > 0)), ("Slides,\nno bounce ahead", slide & (n == 0)), ("Slides,\nbounce ahead", slide & (n > 0)))
    fig, ax = plt.subplots(figsize=(4.4, 2.5), layout="constrained"); w = 0.3
    for s, (f, c, name) in enumerate((("roll+mu", ROLL, "Rolling filter"), ("slip+mu", SLIP, "Slip filter"))):
        for k, (_, m) in enumerate(G):
            m = m & ok; S, N = np.bincount(l[m], E[f][m], len(rec)), np.bincount(l[m], minlength=len(rec)); b = S[pick].sum(1) / np.maximum(N[pick].sum(1), 1); x = k + (s - 0.5) * (w + 0.03); ax.bar(x, E[f][m].mean(), w, color=c, lw=0, label=name if k == 0 else None); ax.plot([x, x], np.percentile(b, (2.5, 97.5)), color=INK, lw=1.0, solid_capstyle="butt")
    ax.set_xticks(range(4), [f"{name}\n({100 * (m & ok).sum() / ok.sum():.0f} % of the time)" for name, m in G]); ax.tick_params(axis="x", labelcolor=INK); ax.grid(axis="x", visible=False); ax.spines["left"].set_visible(False); ax.set_ylabel("Error 0.5 s ahead (mm)"); ax.legend(loc="upper left"); save(fig, "fig_where")


FACTORS = [("Nothing (rolls from the start, no friction at the walls)", "none"), ("Only: thrown with slip", "only_slip"), ("Only: friction at the walls", "only_wall"), ("Only: small effects", "only_small"), ("Only: the spin survives a bounce", "only_memory"),
           ("All, but the spin is lost in a bounce", "no_memory"), ("All, but not thrown with slip", "no_slip"), ("All, but no friction at the walls", "no_wall"), ("All, but no small effects", "no_small"), ("All (simulator B)", "all")]


def factors():
    def best(s, c, f): R = [json.loads(p.read_text()) for p in sorted((root / "outputs/step3_factors" / f"F_{s}_{c}").glob(f"{f}_s*.json"))]; return np.array(min(R, key=lambda r: r["train_error"])["test_mm"])[:, 1] if len(R) >= 3 else None
    fig, ax = plt.subplots(1, 2, figsize=(6.85, 2.9), layout="constrained", sharex=True, sharey=True); y = np.arange(len(FACTORS))[::-1]; left = []
    for a, c, title in zip(ax, ("ideal", "all_real"), ("Ideal camera", "Realistic camera")):
        for k, (_, s) in enumerate(FACTORS):
            e, r = best(s, c, "slip+mu"), best(s, c, "roll+mu")
            if e is None or r is None: left.append(f"{s} {c}"); continue
            m, lo, hi = boot(e - r); keeps = s in ("only_memory", "no_slip", "no_wall", "no_small", "all"); a.plot([lo, hi], [y[k]] * 2, color=SLIP if keeps else REST, lw=1.5, solid_capstyle="butt"); dot(a, m, y[k], SLIP if keeps else REST)
        a.axvline(0, color=INK2, lw=0.8); a.set_yticks(y, [n for n, _ in FACTORS]); a.tick_params(axis="y", labelcolor=INK); a.grid(axis="y", visible=False); a.spines["left"].set_visible(False); a.set_title(title); a.set_xlabel("Slip filter minus rolling filter (mm)\n← slip filter better        rolling filter better →")
    if left: print("  not finished:", ", ".join(left))
    save(fig, "fig_factors")


def launches():
    T = json.loads((root / "outputs/step5_few_all_real.json").read_text()); fig, ax = plt.subplots(figsize=(3.4, 2.5), layout="constrained"); N = (25, 50, 100, 350)
    for m, c, name in (("knet", FOURTH, "KalmanNet"), ("roll+mu", ROLL, "Rolling filter"), ("res(roll+mu)", THIRD, "Rolling filter + network"), ("slip+mu", SLIP, "Slip filter")):
        v = [np.mean([np.nanmean(np.array(x, float)) for x in T[f"C_{n}"][m]]) for n in N]; ax.plot(N, v, color=c, label=name); [dot(ax, n, x, c) for n, x in zip(N, v)]; ax.annotate(name, (350, v[-1]), xytext=(7, 0), textcoords="offset points", va="center")
    ax.set_xscale("log"); ax.set_xticks(N, [str(n) for n in N]); ax.minorticks_off(); ax.set(xlabel="Training launches", ylabel="Error 0.5 s ahead (mm)", ylim=(40, None)); ax.set_xlim(22, 400); save(fig, "fig_launches")


CATCH = [("Perfect knowledge", "true"), ("Slip filter (ours)", "slip+mu"), ("Slip filter + network", "res(slip+mu)"), ("Rolling filter + network", "res(roll+mu)"), ("KalmanNet", "KalmanNet"), ("IMM (roll / slide)", "imm+mu"), ("Rolling filter", "roll+mu"), ("Constant velocity", "constant velocity")]


def catch(cond="all_real"):
    import step_14b_catch_table as T
    ids, R = T.read(cond); g = lambda n: np.mean([[100.0 * T.C.caught(s[i]) for i in ids] for s in R[n]], 0); got = {n: g(n) for n in R}; ref = got["slip+mu"]
    p = CACHE / f"catch_errors_{cond}.json"                                              # 0.5 s error of the methods on the launches of the catch test (free view, no arm in front of the ball)
    if not p.exists():
        import step_11e_evaluate_all as EV
        E = EV.evaluate("B", cond, EV.R.records("C", cond, ids), ["cv", "roll+mu", "imm+mu", "knet", "res(roll+mu)", "slip+mu", "res(slip+mu)"]); p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(dict(ids=ids, error={m: float(np.nanmean([np.nanmean(x[:, 1]) for x in e])) for m, e in E.items()})))
    q = json.loads(p.read_text()); assert q["ids"] == ids, "delete outputs/step16: the launches of the catch test have changed"; err = q["error"]; print("  0.5 s error on these launches:", {m: round(e, 1) for m, e in err.items()})
    fig, ax = plt.subplots(1, 2, figsize=(6.85, 2.7), layout="constrained", gridspec_kw=dict(width_ratios=(1.05, 1))); rows = [r for r in CATCH if r[1] in got]; val = [got[m].mean() for _, m in rows]; b = [None if m == "slip+mu" else boot(got[m] - ref) for _, m in rows]
    bars(ax[0], val, [None if x is None else max(0, ref.mean() + x[1]) for x in b], [None if x is None else ref.mean() + x[2] for x in b], rows, "{:.0f} %"); ax[0].set(title=f"Moving balls that the arm lifts, {len(ids)} launches", xlabel="Share of the launches (%)")
    for m, c, name in (("roll+mu", ROLL, "Rolling filter"), ("slip+mu", SLIP, "Slip filter")):
        X = [(0.0, 100.0)] + [(x * err[m], v) for x in (0.25, 0.5, 0.75, 1.0, 1.5) if (v := T.scaled(cond, m, f"{x:g}", ids)[0]) is not None]
        ax[1].plot(*zip(*X), color=c, label=f"{name}, its errors × 0 to 1.5"); [ax[1].plot(*x, "o", ms=8 if abs(x[0] - err[m]) < 1e-6 else 4.5, mfc=c, mec="white", mew=1.0, zorder=5) for x in X[1:]]
    for k, (m, n) in enumerate((("knet", "KalmanNet"), ("imm+mu", "imm+mu"), ("res(roll+mu)", "res(roll+mu)"), ("res(slip+mu)", "res(slip+mu)"))): ax[1].plot(err[m], got[n].mean(), "o", ms=6, mfc=INK2, mec="white", mew=1.0, zorder=6, label="Other methods" if k == 0 else None)
    ax[1].annotate("large dots: the real methods", (0.99, 0.62), xycoords="axes fraction", ha="right", color=INK2)
    ax[1].set(title="Catches against the forecast error", xlabel="Error 0.5 s ahead (mm)", ylabel="Lifted in motion (%)", ylim=(0, 103), xlim=(0, None)); ax[1].legend(loc="upper right"); save(fig, "fig_catch")


if __name__ == "__main__":
    for f in (ARGS[0].split(",") if ARGS else ("bounce", "errors", "where", "factors", "launches", "catch")): dict(bounce=bounce, errors=errors, where=where, factors=factors, launches=launches, catch=catch)[f]()
