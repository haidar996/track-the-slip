"""AFTER the tests, an analysis: what does the network change in the forecasts of the slip filter on real balls, 0.5 s ahead?  Usage: net_corrects.py 2025|2026
Network: variant "pooled" of experiments/real_ball_2025/net_fair.py on the slip filter (same data, seeds 0 and 1).  Frame of a hit: x towards the wall, y along the wall in the direction of the ball, t = 0 at the hit.
Printed for forecasts that end before the hit, that cross it, and that start after it: mean error per hit of the filter and with the network, mean place of the ball relative to the forecast (x, y), mean change by the network, and how the place error depends on speed and angle."""
import sys; sys.dont_write_bytecode = True; EV = sys.argv[1]; sys.argv = [sys.argv[0], EV, "slip"]
from pathlib import Path
P = Path(__file__).resolve().parents[1] / "real_ball_2025/net_fair.py"; __file__ = str(P); __name__ = "net_fair"; exec(compile(P.read_text(), str(P), "exec"))
s5, s6 = fit(best("learned", "none")), Q["slip+mu"]["numbers"]; far, own, H, nf, no = (O + N, L5, H5, s6, s5) if EV == "2025" else (L5 + H5, O, N, s5, s6); cut = lambda A, w, b: [h for h, x in zip(A, w) if x == b]
D, X, F = data(H, no, True); when = RD.build(H, T.HS)[1]; n = [int(b) for b in D["nb"]]; pick = np.concatenate([np.arange(b) + o // 6 for o, b in zip(D["off"], n)]); tg, ok = D["tg"].reshape(-1, 3, 2)[pick], D["ok"].reshape(-1, 3)[pick].astype(bool); F = F[pick]; hit = np.repeat(np.arange(len(H)), n); t = np.concatenate(when)
Y = []
for s in range(2):
    w = quarter(own, s); c = run([(far, nf), (cut(own, w, False), no)], [(cut(own, w, True), no)], s, "pooled"); net = S.Net(c["scale"]); net.load_state_dict(c["net"])
    with torch.no_grad(): y = net(S.pad((X - c["mean"]) / c["sd"], D)).numpy()
    Y.append(np.concatenate([y[i, :b] for i, b in enumerate(n)]))
C = 1000 * np.mean(Y, 0)[:, 1]; R = 1000 * (tg - F)[:, 1]; g = ok[:, 1]
def before(h): k = (h["td"] > -0.35) & (h["td"] < -0.02); return np.polyfit(h["td"][k], h["xd"][k], 1)[0] if k.sum() > 3 else np.array([np.nan, np.nan])
V = np.array([before(h) for h in H]); side = np.where(V[:, 1] < 0, -1.0, 1.0)[hit]; R[:, 1] *= side; C[:, 1] *= side; speed = np.hypot(*V.T); angle = np.degrees(np.arctan2(np.abs(V[:, 1]), V[:, 0]))
per = lambda k, x: np.array([np.sqrt((x[k & (hit == i)] ** 2).sum(1).mean()) if (k & (hit == i)).any() else np.nan for i in range(len(H))]); avg = lambda k, x: np.array([x[k & (hit == i)].mean(0) if (k & (hit == i)).any() else [np.nan] * 2 for i in range(len(H))])
print(f"{EV}: {len(H)} hits; per hit over all scored forecasts: filter {np.nanmean(per(g, R)):.1f}, with network {np.nanmean(per(g, R - C)):.1f} mm")
print(f"   {'forecast from t':18s}{'hits':>5s}{'filter':>8s}{'network':>8s} | ball relative to forecast x, y (median [quartiles]) | change by the network x, y (median)")
for lab, k in (("ends before hit", t < -0.5), ("crosses the hit", (t >= -0.5) & (t < 0)), ("0 to 0.1 s after", (t >= 0) & (t < 0.1)), ("0.1 to 0.3 s after", (t >= 0.1) & (t < 0.3)), ("0.3 s and later", t >= 0.3)):
    k = k & g
    if len(set(hit[k])) < 15: print(f"   {lab:18s}{len(set(hit[k])):5d}  too few"); continue
    a, b = avg(k, R), avg(k, C); q = lambda x: "{1:+.0f} [{0:+.0f}, {2:+.0f}]".format(*np.nanpercentile(x, [25, 50, 75])); print(f"   {lab:18s}{np.isfinite(a[:, 0]).sum():5d}{np.nanmean(per(k, R)):8.1f}{np.nanmean(per(k, R - C)):8.1f} | {q(a[:, 0]):22s} {q(a[:, 1]):22s} | {np.nanmedian(b[:, 0]):+.0f} {np.nanmedian(b[:, 1]):+.0f}")
rank = lambda x: np.argsort(np.argsort(x)).astype(float)
for lab, k in (("crosses the hit", (t >= -0.5) & (t < 0)), ("after the hit", t >= 0)):
    a, b = avg(k & g, R), avg(k & g, C); f = np.isfinite(a[:, 0]) & np.isfinite(speed)
    for nm, z in (("speed", speed), ("angle to the normal", angle)):
        u = np.nanpercentile(z[f], [0, 33.3, 66.7, 100]); third = [f & (z >= u[i]) & (z <= u[i + 1]) for i in range(3)]; print(f"   {lab}, by {nm:20s}: rank correlation with place error x {np.corrcoef(rank(z[f]), rank(a[f, 0]))[0, 1]:+.2f}, y {np.corrcoef(rank(z[f]), rank(a[f, 1]))[0, 1]:+.2f}; thirds (up to {u[1]:.2f}, {u[2]:.2f}, {u[3]:.2f}): x " + " ".join(f"{np.nanmedian(a[q, 0]):+.0f}" for q in third) + ", y " + " ".join(f"{np.nanmedian(a[q, 1]):+.0f}" for q in third) + " | network x " + " ".join(f"{np.nanmedian(b[q, 0]):+.0f}" for q in third) + ", y " + " ".join(f"{np.nanmedian(b[q, 1]):+.0f}" for q in third))
    print(f"   {lab}: how much of the place error does the network find?  correlation of its change with the place error: x {np.corrcoef(b[f, 0], a[f, 0])[0, 1]:.2f}, y {np.corrcoef(b[f, 1], a[f, 1])[0, 1]:.2f}")
