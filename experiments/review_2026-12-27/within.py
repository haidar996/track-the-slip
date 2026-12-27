"""What does the gain mean for a robot?  An analysis after the tests (review of the whole work, 2026-12-27): share of the single forecasts that are closer to the ball than a tolerance.
Tolerances, chosen before the program was run: 18 mm = half of the free space of a hand with 80 mm opening around a golf ball of 43 mm (the hand of our simulated arm), 43 mm = one diameter of the ball, 90 mm = radius of a robot of the league.
Forecasts: all scored ones of the locked tests, and those made after the hit.  Weighted like the main result: first the share per hit, then the mean over hits.  Intervals: T.compare (whole matches).  Same filters and constants as in the locked tests.
Usage: within.py"""
import sys, json, glob; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.argv = sys.argv[:1]; sys.path[:0] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import numpy as np, slipkf as K, real_data as RD, real_test as T
Y5 = R / "outputs/real_ball_2025"; J = json.loads((Y5 / "result.json").read_text()); HS, TOL = (0.2, 0.5), (18, 43, 90)


class names:
    def __init__(s, keep): s.keep = keep
    def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(s.keep) if (Path(p).parent / f"{k}.npz").exists()]


def hits(y):
    if y == "2026": RD.OFFSET, RD.glob = 12.0, glob; return RD.load_hits(T.NEW)
    RD.OFFSET, RD.glob = J["offset_mm"], names(J["test_matches"]); return RD.load_hits(Y5)


def numbers(y):
    if y == "2026": q = json.loads(T.LOCKED.read_text()); return {"rolling": q["roll+mu"]["numbers"], "slip": q["slip+mu"]["numbers"]}
    return {n: min((json.loads((Y5 / f"learned/{f}_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_mm"])["numbers"] for n, f in (("rolling", "roll"), ("slip", "none"))}


def errors(H, th, slip):
    """Error (mm) of every scored forecast, from the online filter: list per hit of (time, error 0.2 s, error 0.5 s)."""
    out = []
    for h in H:
        D, w = RD.build([h], HS); ok, tg = D["ok"].reshape(-1, 2).astype(bool), D["tg"].reshape(-1, 2, 2); f = K.SlipKF({k: v for k, v in th.items() if k in K.SPEC}, slip, RD.L, None); rows = []; t = h["t"] - h["t"][0]
        for k in range(min(len(t), K.EVERY * len(ok))):
            f.update(t[k], h["Z"][k] if h["use"][k] else None, bool(h["use"][k])); b = k // K.EVERY
            if k % K.EVERY == 0 and ok[b].any(): rows.append([w[0][b], *(1000 * np.hypot(*(np.array(f.forecast(s)[:2]) - tg[b, i])) if ok[b, i] else np.nan for i, s in enumerate(HS))])
        out.append(np.array(rows).reshape(-1, 3))
    return out


for y in ("2026", "2025"):
    H = hits(y); m = np.array([h["match"] for h in H]); q = numbers(y); E = {n: errors(H, q[n], n == "slip") for n in q}; z = np.load((T.NEW if y == "2026" else Y5) / "result.npz", allow_pickle=True); u = slice(None) if y == "2026" else z["kind"] == 0
    for n, k in (("rolling", "E|roll+mu" if y == "2026" else "E|rolling"), ("slip", "E|slip+mu" if y == "2026" else "E|ours")): r = np.array([[np.sqrt(np.nanmean(e[:, i] ** 2)) if np.isfinite(e[:, i]).any() else np.nan for i in (1, 2)] for e in E[n]]); print(f"{y} {n}: RMS per hit against the locked result, largest difference {np.nanmax(np.abs(r - z[k][u][:, :2])):.1e} mm; mean {np.nanmean(r, 0).round(1)}")
    for part, c in (("all forecasts", lambda t: t > -9), ("made after the hit", lambda t: t >= 0)):
        for i, s in enumerate(HS):
            for tol in TOL:
                S = {n: np.array([np.mean(x) if len(x := e[c(e[:, 0]) & np.isfinite(e[:, i + 1]), i + 1] <= tol) else np.nan for e in E[n]]) for n in E}; r = T.compare(S["slip"], S["rolling"], m); print(f"   {y} {part}, {s} s ahead, within {tol} mm: rolling {100 * np.nanmean(S['rolling']):.0f} %, slip {100 * np.nanmean(S['slip']):.0f} %, difference {100 * r['difference']:+.0f} points [{100 * r['low']:+.0f}, {100 * r['high']:+.0f}]")
