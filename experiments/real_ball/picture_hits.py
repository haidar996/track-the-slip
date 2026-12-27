"""Picture of the clean wall hits: speed away from the wall over time, with both motion laws; and an honest test: fit on every second picture, error on the others."""
import sys, os; sys.path.insert(0, "/home/haidar/.local/lib/python3.10/site-packages"); sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from wall_physics import one, two, fit, AFTER
z = np.load(sys.argv[1]); M, keys, path, name = z["M"], list(z["keys"]), z["path"], z["names"]; D = {k: M[:, i] for i, k in enumerate(keys)}; big = 2e4
good = np.flatnonzero((D["seen_before"] > .8) & (D["seen_after"] > .8) & (D["robot"] > 200) & (-D["vn"] > 300) & (D["a_before"] > -1000) & (D["a_before"] < 400)); good = good[np.argsort(D["t"][good])]
def f1(T, Q): u = (Q[4] - Q[0]) / (T[4] - T[0]); return fit(one, [np.r_[Q[0] - u * T[0], u, 300.0]], [-big] * 4 + [0], [big] * 4 + [9000], T, Q, np.array([50, 50, 500, 500, 500.0]))
def f2(T, Q): u = (Q[4] - Q[0]) / (T[4] - T[0]); return fit(two, [np.r_[Q[0] - u * T[0], u, A, 0.0, ts] for A in (1500.0, 4000.0) for ts in (0.08, 0.2, 0.35)], [-big] * 4 + [-9000] * 2 + [0.01], [big] * 4 + [9000] * 2 + [AFTER], T, Q, np.r_[50, 50, 500, 500, 2000, 2000, 0.1])
def slope(t, x, w=5): i = np.arange(len(t) - w + 1); return np.array([[t[j:j + w].mean(), np.polyfit(t[j:j + w], x[j:j + w], 1)[0]] for j in i])
fig, ax = plt.subplots(2, len(good), figsize=(3.1 * len(good), 5.4), sharex=True, squeeze=False)
print("hit            speed in | right after | rolling | lost while sliding | unseen pictures: one step, two steps [mm]")
for c, h in enumerate(good):
    p = path[path[:, 0] == h]; t, n, l = p[:, 1], p[:, 2], p[:, 3]; a, b = t < -1e-6, t > 1e-6; T, Q = t[b], np.c_[n, l][b]; q1, q2 = f1(T, Q)[0], f2(T, Q)[0]; cv = []
    for f, g in ((f1, one), (f2, two)): cv.append(np.sqrt(np.mean([((g(f(T[i::2], Q[i::2])[0], T[1 - i::2]) - Q[1 - i::2]) ** 2).mean() for i in (0, 1)])))
    g = np.linspace(0.002, T[-1], 300); s1, s2 = [np.gradient(m(q, g), g, axis=0) for m, q in ((one, q1), (two, q2))]
    for r, (x, lab) in enumerate(((n, "away from the wall"), (l * np.sign(D["vl"][h]), "along the wall"))):
        for m in (a, b): s = slope(t[m], x[m]); ax[r, c].plot(s[:, 0], s[:, 1] / 1000, "o", ms=3, color="#444", zorder=3)
        sg = 1 if r == 0 else np.sign(D["vl"][h]); ax[r, c].plot(g, sg * s1[:, r] / 1000, "--", lw=1.4, color="#c2571a"); ax[r, c].plot(g, sg * s2[:, r] / 1000, lw=1.8, color="#2a6fbb"); ax[r, c].axhline(0, lw=.6, color="#999"); ax[r, c].axvline(0, lw=.6, color="#999")
        if c == 0: ax[r, c].set_ylabel(f"speed {lab} [m/s]")
    ax[0, c].set_title(f"wall {name[int(D['wall'][h])]}, camera {D['cam'][h]:.0f}, {-D['vn'][h] / 1000:.2f} m/s", fontsize=9); ax[1, c].set_xlabel("time after the hit [s]"); e = q2[2:4] - q2[4:6] * q2[6]
    print(f"  {name[int(D['wall'][h])]} camera {D['cam'][h]:.0f}   {-D['vn'][h] / 1000:5.2f}   |  {q2[2] / 1000:5.2f} ({q2[2] / -D['vn'][h]:.2f}) | {e[0] / 1000:5.2f} ({e[0] / -D['vn'][h]:.2f}) |  {1 - e[0] / q2[2]:4.0%} in {q2[6]:.2f} s   |  {cv[0]:5.2f}  {cv[1]:5.2f}    spin kept (solid ball 0.4 / 0.38): {(q2[2] - 1.4 * e[0]) / .4 / -D['vn'][h]:.2f} / {(q2[2] - 1.38 * e[0]) / .38 / -D['vn'][h]:.2f}")
ax[0, 0].plot([], [], "o", ms=3, color="#444", label="real ball (5 pictures each)"); ax[0, 0].plot([], [], "--", color="#c2571a", label="one step: rolls at once"); ax[0, 0].plot([], [], color="#2a6fbb", label="two steps: slides, then rolls"); fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=9)
for x in ax.flat: x.spines[["top", "right"]].set_visible(False); x.tick_params(labelsize=8)
fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(sys.argv[2], dpi=110)
