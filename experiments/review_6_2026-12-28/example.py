"""Review 6: one real wall hit for the new figure (distance from the wall against time, with one forecast of both filters).
Rule for the choice, written before the first run (2026-12-28), so that no nice case is picked: test hits of 2025 (the larger event); of every hit the first scored forecast that is made at least 0.1 s after the hit and whose target 0.5 s ahead was seen;
gain = error of the slip filter minus error of the rolling filter for this ONE forecast; the figure shows the hit with the MEDIAN gain (lower median if the number is even).  Published constants; an illustration, not a result.
Writes outputs/review_6/example.npz.  Run from ball_estimation/:  python3 -W ignore -B experiments/review_6_2026-12-28/example.py"""
import sys, json; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.argv = sys.argv[:1]; sys.path[:0] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import numpy as np, slipkf as K, real_data as RD
Y5 = R / "outputs/real_ball_2025"; J = json.loads((Y5 / "result.json").read_text()); best = lambda f: min((json.loads((Y5 / f"learned/{f}_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_mm"])["numbers"]


class names:
    def __init__(s, keep): s.keep = keep
    def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(s.keep) if (Path(p).parent / f"{k}.npz").exists()]


RD.OFFSET, RD.glob = J["offset_mm"], names(J["test_matches"]); H = RD.load_hits(Y5); TH = {"rolling": (best("roll"), False), "slip": (best("none"), True)}; AHEAD = np.round(np.arange(0, 0.501, 0.02), 2); rows = []
for i, h in enumerate(H):
    D, w = RD.build([h], (0.5,)); ok, tg = D["ok"].reshape(-1).astype(bool), D["tg"].reshape(-1, 2); b = np.flatnonzero(ok & (w[0] >= 0.1))
    if not len(b): continue
    b = b[0]; t = h["t"] - h["t"][0]; F = {}
    for n, (th, slip) in TH.items():
        f = K.SlipKF({k: v for k, v in th.items() if k in K.SPEC}, slip, RD.L, None)
        for k in range(K.EVERY * b + 1): f.update(t[k], h["Z"][k] if h["use"][k] else None, bool(h["use"][k]))
        F[n] = np.array([f.forecast(s)[:2] for s in AHEAD])
    e = {n: 1000 * np.hypot(*(F[n][-1] - tg[b])) for n in F}; rows.append((e["slip"] - e["rolling"], i, float(w[0][b]), e["rolling"], e["slip"], F))
rows.sort(key=lambda r: r[0]); g, i, start, a, b, F = rows[(len(rows) - 1) // 2]; h = H[i]
print(f"{len(rows)} hits with such a forecast; median gain {g:+.1f} mm (quarters {rows[len(rows) // 4][0]:+.1f}, {rows[3 * len(rows) // 4][0]:+.1f}); hit {i}, match {h['match']}, event {h['event']}; forecast made {start:.3f} s after the hit; error {a:.1f} mm (rolling) and {b:.1f} mm (slip); speed to the wall {h['speed']:.2f} m/s")
np.savez_compressed(R / "outputs/review_6/example.npz", t=h["td"], away=RD.L - h["xd"][:, 0], along=h["xd"][:, 1], start=start, ahead=AHEAD, rolling=np.c_[RD.L - F["rolling"][:, 0], F["rolling"][:, 1]], slip=np.c_[RD.L - F["slip"][:, 0], F["slip"][:, 1]], error=np.array([a, b]), gain=g, hits=len(rows), speed=h["speed"])
