"""Analysis after the tests, no test: does the lead of the slip filter grow with the speed that the ball loses while it slides after the bounce?
Loss = speed right after the wall minus speed when it rolls again, as a share of the speed before the wall.  Two ways to measure it, both without any filter:
  fit      columns "out" and "roll" of the motion law with hops, fitted to the pictures after the hit by the reading program (all_hits.py)
  direct   straight lines: speed in the first 0.1 s ("early") minus speed 0.35 to 0.5 s after the hit ("late")
Lead = error of the rolling filter minus error of the slip filter, 0.5 s ahead, from the stored results of the two locked tests.
Run from ball_estimation/:  python3 -W ignore -B experiments/review_2026-12-26/second_loss.py  ->  logs/review_second_loss.log"""
import json, glob, numpy as np
from scipy.stats import spearmanr
def fits(folder, keep, ids):
    """One view per hit, chosen as in real_data.load_hits."""
    T = {}
    for k in keep:
        z = np.load(f"{folder}/fits/{k}.npz"); c = {n: i for i, n in enumerate(z["keys"])}; M = z["M"]; length = json.loads(str(np.load(f"{folder}/{k}.npz")["info"]))["length"]
        if not len(M): continue
        U = M[M[:, c["useful"]] == 1]
        for e in np.unique(U[:, c["event"]]):
            v = U[U[:, c["event"]] == e]; seen = np.round(v[:, c["seen_before"]] + v[:, c["seen_after"]], 3); q = v[np.lexsort((v[:, c["cam"]], -seen))[0]]; T.setdefault(k[8:], []).append([*(q[c[n]] for n in ("out", "roll", "early", "late", "vn")), length])
    out = []
    for m in dict.fromkeys(ids): assert len(T[m]) == (ids == m).sum(), m; out += T[m]
    return np.array(out)
stem = lambda f: f.split("/")[-1][:-4]; R = json.load(open("outputs/real_ball_2025/result.json")); z5 = np.load("outputs/real_ball_2025/result.npz", allow_pickle=True); u = z5["kind"] == 0; z6 = np.load("outputs/real_ball_test/result.npz")
D = {"2026": (z6["match"], fits("outputs/real_ball_test", sorted(stem(f) for f in glob.glob("outputs/real_ball_test/fits/2026-*.npz")), z6["match"]), z6["E|roll+mu"][:, 1] - z6["E|slip+mu"][:, 1]), "2025": (z5["match"][u], fits("outputs/real_ball_2025", sorted(R["test_matches"]), z5["match"][u]), z5["E|rolling"][u, 1] - z5["E|ours"][u, 1])}
v6 = np.asarray(z6["speed"]); assert np.allclose(v6, D["2026"][1][:, 4] / 1000) and np.allclose(z5["speed"][u], D["2025"][1][:, 4] / 1000); print("the speeds of the hits agree with the stored results: same hits, same order")
rng = np.random.default_rng(0); md = np.nanmedian
def ci(f, m, n=2000):
    q = np.unique(m); w = {x: np.flatnonzero(m == x) for x in q}; return np.nanpercentile([f(np.concatenate([w[x] for x in rng.choice(q, len(q))])) for _ in range(n)], [2.5, 97.5])
for y, (m, F, lead) in D.items():
    for name, a, b in (("fit", 0, 1), ("direct", 2, 3)):
        loss = F[:, a] - F[:, b]; lo, hi = ci(lambda i: md(loss[i]), m); print(f"{y} {name:6s}: leaves the wall with {100 * md(F[:, a]):.0f} %, rolls with {100 * md(F[:, b]):.0f} %; loss in between {100 * md(loss):.0f} points [{100 * lo:.0f}, {100 * hi:.0f}] (median of the hits)")
        for L in (9000, 12000): s = F[:, 5] == L; print(f"        {L // 1000:2d} m field: {s.sum():3d} hits, {len(set(m[s])):2d} matches: {100 * md(F[s, a]):.0f} -> {100 * md(F[s, b]):.0f} %, loss {100 * md(loss[s]):.0f} points, lead {np.nanmean(lead[s]):.1f} mm")
print("\nlead of the slip filter by the size of the loss (all 523 hits, direct measurement)")
m = np.concatenate([y + x for y, x in (("2026 ", D["2026"][0]), ("2025 ", D["2025"][0]))]) if False else np.r_[["2026 " + x for x in D["2026"][0]], ["2025 " + x for x in D["2025"][0]]]; F = np.r_[D["2026"][1], D["2025"][1]]; lead = np.r_[D["2026"][2], D["2025"][2]]; ev = np.r_[np.zeros(len(D["2026"][2])), np.ones(len(D["2025"][2]))]
for name, a, b in (("direct", 2, 3), ("fit", 0, 1)):
    loss = F[:, a] - F[:, b]; o = np.isfinite(loss) & np.isfinite(lead); e = np.quantile(loss[o], [0, .25, .5, .75, 1])
    for lo, hi in zip(e[:-1], e[1:]): s = o & (loss >= lo) & ((loss < hi) | (hi == e[-1])); q = ci(lambda i: lead[i][s[i]].mean() if s[i].any() else np.nan, m, 1000); print(f"   {name}: loss {100 * lo:4.0f} to {100 * hi:3.0f} points: lead {lead[s].mean():5.1f} mm [{q[0]:.1f}, {q[1]:.1f}], {s.sum()} hits ({(ev[s] == 0).sum()} of 2026, {(ev[s] == 1).sum()} of 2025)")
    for w, t in ((ev == 0, "2026"), (ev == 1, "2025"), (ev >= 0, "both")): s = o & w; r = spearmanr(loss[s], lead[s])[0]; i0 = np.flatnonzero(s); mm = m[s]; q = ci(lambda i: spearmanr(loss[s][i], lead[s][i])[0], mm, 1000); print(f"   {name}: rank correlation between loss and lead, {t}: {r:.2f} [{q[0]:.2f}, {q[1]:.2f}]")
    k = np.unique(m[o]); A = np.array([[md(loss[o & (m == x)]), np.nanmean(lead[o & (m == x)])] for x in k]); print(f"   {name}: over the {len(k)} matches: rank correlation {spearmanr(*A.T)[0]:.2f}")
