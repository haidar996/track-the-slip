"""How many real recordings contain a second wall contact soon after (or before) the main one, so that the ball may meet it while it still slides?  Only positions are used, no filter and no error.
In simulator C this is the case in which the memory of the spin pays (constant_slip/where.py).  Run from ball_estimation/."""
import sys, json; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.argv = ["x", "none"]; sys.path[:0] = [str(R / "experiments/real_ball_2025"), str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import numpy as np, test25 as Q
OUT = R / "outputs/review_second_contact"; OUT.mkdir(exist_ok=True); J = json.loads((Q.NEW / "result.json").read_text())
def second(h):
    """Time (s, main hit = 0) at which the ball turns back at the side wall y = +-6, or nan.  From positions only."""
    t, y = h["td"], h["xd"][:, 1]; s = np.sign(np.median(y)); d = 6.0 - s * y; i = int(np.argmin(d))
    if d[i] > 0.05 or i < 3 or i > len(t) - 4: return np.nan
    a, b = np.polyfit(t[max(0, i - 6):i + 1], d[max(0, i - 6):i + 1], 1)[0], np.polyfit(t[i:i + 7], d[i:i + 7], 1)[0]
    return t[i] if a < -0.1 and b > 0.05 else np.nan
near = every = 0; k26 = sorted(p.stem for p in (Q.T.NEW / "fits").glob("2026-*.npz"))
for n, f in (("2026 test", lambda: Q.hits(Q.T.NEW, k26, 12.0, OUT / "tmp_sc26")), ("2025 test", lambda: Q.hits(Q.NEW, J["test_matches"], J["offset_mm"], OUT / "tmp_sc25")), ("2025 learning", lambda: Q.hits(Q.NEW, J["learning_matches"], J["offset_mm"], OUT / "tmp_sc25l")), ("2026 learning", lambda: Q.old_hits(OUT / "tmp_scold"))):
    H, cam, kind = f()[:3]; t2 = np.array([second(h) for h in H]); m = np.array([h["match"] for h in H])
    for k in np.unique(kind):
        w = (kind == k) & np.isfinite(t2); a = t2[w]; print(f"{n}, kind {k}: {(kind == k).sum()} recordings, second wall contact in {w.sum()} ({len(set(m[w]))} matches); main hit first and second one within 0.3 s: {((a > 0) & (a <= .3)).sum()}, later {(a > .3).sum()}; side wall up to 0.3 s BEFORE the main hit: {((a < 0) & (a >= -.3)).sum()}, earlier {(a < -.3).sum()};  times", np.sort(a).round(2)[:40])
        if "test" in n and k == 0: near += int((np.abs(a) <= .3).sum()); every += int((kind == 0).sum())
print(f"Both tests together: a second wall contact within 0.3 s of the main one in {near} of {every} recordings")
