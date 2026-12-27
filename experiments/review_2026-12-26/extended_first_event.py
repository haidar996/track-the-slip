"""AFTER the tests, an analysis and no test.  Rules written on 2026-12-27 before the first run: the extended filter on the 242 test hits of the FIRST event (RoboCup 2026).
Why: on these hits a network improves our filter by 9.3 mm (net_fair.py 2026 slip), mostly directly after the hit and along the wall (net_corrects.py), so our law misses something there.  On the 90 old hits of 2026 the extended filter
(hops, view of the camera on a hopping ball, three starts) was better than ours, 56.6 against 63.1 mm.  Question: is this known physics what the network corrects?
Filters: the four of the locked test of 2025 with the constants learned on the old hits of 2026 (outputs/real_ball_2025/learned_2026).  Nothing is learned or chosen here.  The extended filter was never run on these 242 hits.
Comparisons 0.5 s ahead (0.2 and 1.0 s are printed, too), error per hit, intervals over matches: extended against ours, against rolling + hop, and against the networks (few and many hits, on the rolling and on our filter); the same against the networks for 2025.
Reported whatever comes out; run once (the result file is not overwritten)."""
import sys; sys.dont_write_bytecode = True; sys.argv = sys.argv[:1]
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "experiments/real_ball_2025"))
import test25 as Q, numpy as np, json, time
f, out = Q.T.NEW, R / "outputs/review_extended_2026"; out.mkdir(exist_ok=True); assert not (out / "result.npz").exists(), "done already"
z = np.load(f / "result.npz"); k = sorted(p.stem for p in (f / "fits").glob("2026-*.npz")); H, cam, kind, _ = Q.hits(f, k, 12.0, out / "tmp"); H = [h for h, x in zip(H, kind) if x == 0]; cam = cam[kind == 0]; m = np.array([h["match"] for h in H]); Q.RD.OFFSET = 12.0
print(f"{time.strftime('%F %T')}: {len(H)} normal hits from {len(set(m))} matches; same hits and order as in the locked test: {len(H) == len(z['match']) and list(m) == list(z['match'])}")
E, _, bad = Q.errors(H, cam, {"": Q.NEW / "learned_2026"}); print("errors that are no numbers", bad); E["tested rolling"], E["tested ours"] = z["E|roll+mu"], z["E|slip+mu"]
N = Q.NEW; net = lambda y, few: {"net rolling, few": np.load(N / "net" / few), "net rolling, many": np.load(N / f"net_fair/{y}_{'pooled' if y == '2026' else 'tuned'}.npy").mean(0), "net ours, few": np.load(N / f"net_fair/{y}_own_slip.npy").mean(0), "net ours, many": np.load(N / f"net_fair/{y}_pooled_slip.npy").mean(0)}
E |= net("2026", "2026_90.npy"); z5 = np.load(N / "result.npz", allow_pickle=True); u = z5["kind"] == 0; E5 = {n: z5["E|" + n][u] for n in ("rolling", "ours", "rolling + hop", "extended")} | net("2025", "2025_40.npy"); m5 = z5["match"][u]; np.savez(out / "result.npz", match=m, **E)
for y, e, mm in (("2026", E, m), ("2025", E5, m5)):
    print(f"\n{y}, mean error 0.2 / 0.5 / 1.0 s ahead (mm):"); [print(f"   {n:18s}", np.nanmean(x, 0).round(1)) for n, x in e.items()]
    for b in ("tested ours" if y == "2026" else "ours", "ours", "rolling + hop", "net rolling, few", "net rolling, many", "net ours, few", "net ours, many")[y == "2025":]:
        for j, t in enumerate(Q.HS): r = Q.compare(e["extended"][:, j], e[b][:, j], mm); print(f"   extended against {b:18s} {t} s: {r['b']:.1f} -> {r['a']:.1f} mm, {r['difference']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}], better in {r['hits_better']} of {r['hits']} hits and {r['matches_better']} of {r['matches']} matches")
