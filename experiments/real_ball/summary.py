"""Summary of all useful wall hits of real balls (files of all_hits.py). One hit = one line, also when two cameras saw it:
the view with the larger share of seen pictures counts, and if both are equal the one with the smaller number of the camera (rule fixed before the summary was made).
Hits of the same match are not independent, so the intervals come from a bootstrap over MATCHES.
Run with: python3 -I -B summary.py FOLDER_WITH_FITS picture.png"""
import sys, glob, os; sys.path.insert(0, "/home/haidar/.local/lib/python3.10/site-packages")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
files = sorted(glob.glob(sys.argv[1] + "/2026-*.npz")); rows, path, arrivals, clean = [], [], 0, 0
for i, f in enumerate(files):
    z = np.load(f); M, K = z["M"], list(z["keys"]); c = {k: j for j, k in enumerate(K)}
    if len(M) == 0: continue
    ev = M[:, c["event"]]; arrivals += len(np.unique(ev)); clean += len(np.unique(ev[M[:, c["clean"]] == 1])); U = M[M[:, c["useful"]] == 1]
    for e in np.unique(U[:, c["event"]]):
        v = U[U[:, c["event"]] == e]; seen = np.round(v[:, c["seen_before"]] + v[:, c["seen_after"]], 3); m = v[np.lexsort((v[:, c["cam"]], -seen))[0]].copy(); m[c["match"]] = i; rows.append(m); p = z["path"]; path.append(p[(p[:, 1] == e) & (p[:, 2] == m[c["cam"]])][:, 3:])
M = np.array(rows); D = {k: M[:, j] for k, j in c.items()}; n = len(M); g = D["match"].astype(int); G = [np.flatnonzero(g == i) for i in np.unique(g)]; rng = np.random.default_rng(0)
def ci(x, f=np.median): b = [f(x[np.concatenate([G[j] for j in rng.integers(0, len(G), len(G))])]) for _ in range(4000)]; return f"{f(x):.2f} [{np.percentile(b, 2.5):.2f}, {np.percentile(b, 97.5):.2f}]"
print(f"{len(files)} matches, {arrivals} arrivals at a wall, {clean} clean, {n} USEFUL hits in {len(G)} matches; per match: {sorted((len(x) for x in G), reverse=True)}"); print("speed towards the wall [m/s], smallest / 25 % / median / 75 % / largest:", np.round(np.percentile(D["vn"], [0, 25, 50, 75, 100]) / 1000, 2)); print("noise of the position before the hit [mm], 25 / 50 / 75 %:", np.round(np.percentile(D["noise"], [25, 50, 75]), 2))
for tag, txt in (("", "both laws may hop"), ("_nohop", "without hops")):
    a, b = D["e1" + tag], D["e2" + tag]; lost = 1 - D["roll" + tag] / D["out" + tag]
    print(f"\n{txt}: error on unseen pictures, median [95 % interval over matches]: rolls at once {ci(a)} mm, slides then rolls {ci(b)} mm; ratio {ci(b / a)}\n   slides-then-rolls is better in {(b < a).sum()} of {n} hits, Wilcoxon one-sided p = {wilcoxon(b, a, alternative='less').pvalue:.1e}; matches in which its median is better: {sum(np.median(b[x]) < np.median(a[x]) for x in G)} of {len(G)}")
    print(f"   speed away from the wall as share of the speed before: right after {ci(D['out' + tag])}, rolling again {ci(D['roll' + tag])}; lost in between {ci(lost)}")
print(f"\nwithout any law: speed in the first 0.1 s {ci(D['early'])}, 0.35 to 0.5 s after the hit {ci(D['late'])}; sliding time {ci(D['slide'])} s"); s = D["vn"] > 1500
if s.sum() > 3: h = D["hop"][s]; print(f"hop speed up / speed before, {s.sum()} hits faster than 1.5 m/s: median {np.median(h):.2f}, middle half {np.percentile(h, 25):.2f} to {np.percentile(h, 75):.2f}   (a solid ball that grips the wall: 0.29)")
for lo, hi in ((600, 1000), (1000, 1700), (1700, 9000)):
    s = (D["vn"] >= lo) & (D["vn"] < hi); print(f"   {lo / 1000:.1f} to {hi / 1000:.1f} m/s: {s.sum():3d} hits, error {np.median(D['e1'][s]):.2f} -> {np.median(D['e2'][s]):.2f} mm, lost {np.median(1 - D['roll'][s] / D['out'][s]):.0%}") if s.any() else None
np.savez(sys.argv[1] + "/summary.npz", M=M, keys=np.array(K), files=np.array([os.path.basename(f) for f in files]))
if len(sys.argv) > 2:                                                                                                         # picture: speed away from the wall, every hit divided by its own speed before the wall
    t = np.r_[np.arange(-0.20, -0.03, 0.02), np.arange(0.04, 0.47, 0.02)]; V = np.full((n, len(t)), np.nan)
    for i, p in enumerate(path):
        for j, x in enumerate(t):
            s = (np.abs(p[:, 0] - x) <= 0.028) & ((p[:, 0] > 0.002) if x > 0 else (p[:, 0] < -0.002))
            if s.sum() >= 3 and abs(x) > 0.025: V[i, j] = np.polyfit(p[s, 0], p[s, 1], 1)[0] / D["vn"][i]
    q = np.nanpercentile(V, [25, 50, 75], axis=0); fig, ax = plt.subplots(figsize=(6.4, 3.6)); neg, pos = t < 0, t > 0; [ax.plot(t[s], v[s], color="#9aa3ad", lw=.5, alpha=.35) for v in V for s in (neg, pos)]
    for s in (neg, pos): ax.fill_between(t[s], q[0][s], q[2][s], color="#2a6fbb", alpha=.22, lw=0); ax.plot(t[s], q[1][s], color="#2a6fbb", lw=2.2)
    ax.axhline(0, color="#666", lw=.6); ax.axvline(0, color="#666", lw=.6); ax.set(xlabel="time after the wall hit [s]", ylabel="speed away from the wall\n(share of the speed before the hit)", ylim=(-1.25, 1.0)); ax.text(0.37, .60, "rolls again", color="#333"); ax.text(0.03, .86, "slides and loses speed", color="#333"); ax.text(-.19, -.85, "rolls to the wall", color="#333"); ax.set_title(f"{n} wall hits of real golf balls, RoboCup 2026 (blue: median and middle half)", fontsize=10); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(sys.argv[2], dpi=140)
