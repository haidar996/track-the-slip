"""Real wall hits (outputs/real_ball) -> the data format of our locked filter program (slipkf.py).  Nothing locked is changed.

One recording = one useful hit, from up to 1.0 s before the wall to 1.0 s after it.  It starts later / ends earlier if a robot is within 20 cm, if a goal is within 10 cm, if the ball flew before (above 4 cm), or if the ball is lost.
Version 2 (2026-12-25, 01:49) corrects three errors of version 1, which is kept (version=1): the robot rule looked only at the saved robot positions (every 55 ms) and missed a contact with a fast ball; the goals were forgotten
(the filters do not know goals); about 1 % of the picture times in the logs are wrong by up to 14 ms (check_clock.py), now the regular clock of the camera is used.
Coordinates (m): the wall that is hit is x = +L, the nearest side wall is y = +L or -L, the other two walls are far away, no arm: geometry(L, None).
A picture without the ball is kept as a picture without a measurement, so the time steps are the real ones (73 per second).  Truth = the later camera positions of the same camera (noise about 1 mm).
Forecasts are scored as in all earlier tests: every 6th picture, at least 0.1 s after the first one, speed at least 0.05 m/s.
Run the check with: python3 -B real_data.py"""
import sys, json, glob, os, ast
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT), str(HERE)]
import slipkf as K
from wall_hits import tracks
from read_matches import walls_of
FOLDER, L, OFFSET, SPAN, NEAR = ROOT / "outputs" / "real_ball", 6.0, 12.0, 1.0, 200.0          # OFFSET: the balls turn 12 mm (median of the learning hits) before the place that follows from the field size of the league
GEO = K.geometry(L, None)


def clock(k, t):
    """The camera takes pictures at a constant rate: straight line through time against picture number, without the wrong times."""
    s = np.ones(len(k), bool)
    for _ in range(6):
        p = np.polyfit(k[s], t[s], 1); r = np.abs(t - np.polyval(p, k)); s = r <= max(0.0015, np.median(r))
    return np.polyval(p, k)


def contacts(R, t, P, info):
    """Times (every 5 ms) at which a robot is within 20 cm or a goal within 10 cm of the ball.  R: time, team, x, y, number.  Robots are interpolated between their saved positions."""
    f = np.arange(t[0], t[-1], 0.005); b = np.c_[np.interp(f, t, P[:, 0]), np.interp(f, t, P[:, 1])]; bad = np.zeros(len(f), bool)
    for g in np.unique(R[:, [1, 4]], axis=0):
        r = R[(R[:, 1] == g[0]) & (R[:, 4] == g[1])]; r = r[np.argsort(r[:, 0])]; j = np.clip(np.searchsorted(r[:, 0], f), 1, max(len(r) - 1, 1)); near = np.abs(r[np.clip(j, 0, len(r) - 1), 0] - f) < 0.15; near |= np.abs(r[j - 1, 0] - f) < 0.15
        bad |= near & (np.hypot(np.interp(f, r[:, 0], r[:, 2]) - b[:, 0], np.interp(f, r[:, 0], r[:, 3]) - b[:, 1]) < NEAR)
    x0, y0 = info["length"] / 2, info["goal_width"] / 2 + 20; dx = np.maximum(np.maximum(x0 - np.abs(b[:, 0]), np.abs(b[:, 0]) - x0 - info["goal_depth"] - 20), 0); dy = np.maximum(np.abs(b[:, 1]) - y0, 0); return f[bad | (np.hypot(dx, dy) < 100)]


def load_hits(folder=FOLDER, version=2):
    H = []
    for f in sorted(glob.glob(str(folder / "fits" / "2026-*.npz"))):
        F, raw = np.load(f), np.load(folder / os.path.basename(f)); c = {k: i for i, k in enumerate(F["keys"])}; M = F["M"]; info = json.loads(str(raw["info"])); W = walls_of(info); rb = info["ball_radius"] or 21.5
        if len(M) == 0: continue
        src = next((v[0] for s, v in ast.literal_eval(info["trackers"]).items() if "TIGERs" in s), 0); U = M[M[:, c["useful"]] == 1]
        for e in np.unique(U[:, c["event"]]):
            v = U[U[:, c["event"]] == e]; seen = np.round(v[:, c["seen_before"]] + v[:, c["seen_after"]], 3); m = v[np.lexsort((v[:, c["cam"]], -seen))[0]]          # the same rule as in summary.py
            th = m[c["time"]] + info["t_start"]; ax, sg, _, wall = W[int(m[c["wall"]])]; b = raw["balls"]; b = b[(b[:, 0] == e) & (b[:, 2] == m[c["cam"]])][:, 1:]; r = next(r for r in tracks(b) if np.abs(b[r, 0] - th).min() < 1e-6)
            t, P, fr = b[r, 0] - th, b[r, 2:4], b[r, 6].astype(int); lo, hi = -SPAN, SPAN
            R = raw["robots"]; R = R[R[:, 0] == e][:, 1:]; tr = R[:, 0] - th; near = tr[(np.hypot(np.interp(tr, t, P[:, 0]) - R[:, 2], np.interp(tr, t, P[:, 1]) - R[:, 3]) < NEAR) & (tr > t[0]) & (tr < t[-1])]
            if version > 1: near = contacts(np.c_[tr, R[:, 1:]], t, P, info)
            T = raw["tball"]; T = T[(T[:, 0] == e) & (T[:, 2] == src)]; high = T[1000 * T[:, 5] > 40, 1] - th
            for q, d in ((near, .03), (high, .02)): lo = max([lo, *(q[q < 0] + d)])
            hi = min([hi, *(near[near > 0] - .03)]); s = (t >= lo) & (t <= hi); t, P, fr = t[s], P[s], fr[s]
            side = (W[2][3] if ax == 0 else W[0][3]) - rb - OFFSET; l = P[:, 1 - ax]; lh = m[c["along"]]; x = np.c_[L - (wall - rb - OFFSET - sg * P[:, ax]) / 1000, L * np.sign(lh) + (l - np.sign(lh) * side) / 1000]
            k = fr - fr[0]; ok = np.r_[True, np.diff(k) > 0]; k, t, x = k[ok], t[ok], x[ok]; rate = (t[-1] - t[0]) / k[-1]; n = k[-1] + 1; regular = version > 1 and 0.012 < rate < 0.016
            if not 0.012 < rate < 0.016: k = np.rint((t - t[0]) / np.median(np.diff(t))).astype(int); n = k[-1] + 1                                             # the picture numbers jumped: use the times
            if regular: t = clock(k, t)
            Z, use = np.zeros((n, 2)), np.zeros(n, bool); Z[k], use[k] = x, True
            H.append(dict(match=os.path.basename(f)[8:-4], event=int(e), regular=regular, speed=m[c["vn"]] / 1000, t=np.interp(np.arange(n), k, t), Z=Z, use=use, td=t, xd=x))
    return H


def target(h, when):
    """Camera position at the times `when` (between two neighbouring pictures), and whether it exists."""
    t, x = h["td"], h["xd"]; j = np.clip(np.searchsorted(t, when), 1, len(t) - 1); good = (when >= t[0]) & (when <= t[-1]) & (t[j] - t[j - 1] < 0.03); return np.c_[np.interp(when, t, x[:, 0]), np.interp(when, t, x[:, 1])], good


def build(H, hs, phase=None):
    """The same dict as slipkf.make_data.  phase=(a, b): score only forecasts made between a and b seconds after the hit."""
    nb, off, k2, z12, dt12, z, use, dt, ok, tg, count, when, at = [], [0], [], [], [], [], [], [], [], [], [], [], 0
    for h in H:
        t, E = h["t"], K.EVERY; q = np.flatnonzero(h["use"]); a, b = q[0], q[1]; g = np.arange(0, len(t), E); near = [np.abs(h["td"] - x) <= 0.05 for x in t[g]]
        v = np.array([np.hypot(*np.polyfit(h["td"][m], h["xd"][m], 1)[0]) if m.sum() > 2 else 0.0 for m in near]); base = (g >= b) & (t[g] - t[a] >= K.WARM) & (v >= 0.05)
        if phase is not None: base &= (t[g] >= phase[0]) & (t[g] < phase[1])
        X, G = zip(*[target(h, t[g] + s) for s in hs]); o = np.stack([base & y for y in G], -1); n = np.flatnonzero(o.any(-1))[-1] + 1 if o.any() else 0; m = min(E * n, len(t)); pad = E * n - m
        nb.append(n); k2.append(b); z12.append(np.r_[h["Z"][a], h["Z"][b]]); dt12.append(t[b] - t[a]); d = np.diff(t, prepend=t[0]); z.append(np.r_[h["Z"][:m], np.zeros((pad, 2))]); use.append(np.r_[h["use"][:m], np.zeros(pad, bool)]); dt.append(np.r_[d[:m], np.full(pad, 0.0136)])
        ok.append(o[:n]); tg.append(np.stack(X, 1)[:n]); count.append(o.sum(0)); when.append(t[g][:n]); at += E * n; off.append(at)
    f = K._f; return dict(n=len(H), hs=tuple(hs), count=np.array(count), nb=np.array(nb, np.int32), off=np.array(off[:-1], np.int32), k2=np.array(k2, np.int32), z12=f(np.array(z12)), dt12=f(np.array(dt12)), z=f(np.concatenate(z)), use=np.ascontiguousarray(np.concatenate(use), np.uint8),
                          dt=f(np.concatenate(dt)), ok=np.ascontiguousarray(np.concatenate(ok), np.uint8), tg=f(np.concatenate(tg)), tau=f(np.zeros(sum(nb)))), when


def straight(H, hs, phase=None, span=0.10):
    """Simple base line: straight on with the speed of the last 0.1 s, no wall."""
    out = np.full((len(H), len(hs)), np.nan)
    for i, h in enumerate(H):
        D, w = build([h], hs, phase); o = D["ok"].reshape(-1, len(hs)); X = D["tg"].reshape(-1, len(hs), 2); e = [[] for _ in hs]
        for b in np.flatnonzero(o.any(1)):
            m = (h["td"] <= w[0][b] + 1e-9) & (h["td"] >= w[0][b] - span); p = np.polyfit(h["td"][m] - w[0][b], h["xd"][m], 1) if m.sum() > 1 else None
            for j, s in enumerate(hs):
                if o[b, j] and p is not None: e[j].append(((p[1] + p[0] * s - X[b, j]) ** 2).sum())
        out[i] = [np.sqrt(np.mean(x)) if x else np.nan for x in e]
    return out


if __name__ == "__main__":
    H = load_hits(); hs = (0.2, 0.5, 1.0); D, when = build(H, hs); T = np.array([[h["t"][0], h["t"][-1]] for h in H]); print(f"{len(H)} hits, {len(set(h['match'] for h in H))} matches; start {np.round(np.percentile(T[:, 0], [10, 50, 90]), 2)} s, end {np.round(np.percentile(T[:, 1], [10, 50, 90]), 2)} s; pictures without the ball {100 * (1 - np.concatenate([h['use'] for h in H]).mean()):.1f} %")
    print("scored forecasts per hit (0.2 / 0.5 / 1.0 s), median:", np.median(D["count"], 0), "  hits without any:", (D["count"] == 0).sum(0)); X = np.concatenate([h["xd"] for h in H]); print("largest x and |y| (m), must stay near or below", L, ":", X[:, 0].max().round(3), np.abs(X[:, 1]).max().round(3))
    for f in ("roll+mu", "slip+mu"):                                                              # check: the online filter, picture by picture, must give the same errors as the fast program
        th = min((json.load(open(ROOT / f"outputs/step3/B_all_real/{f}_s{j}.json")) for j in range(3)), key=lambda r: r["train_error"])["numbers"]; slip = f.startswith("slip"); fast = K.launch_rms(th, D, GEO, slip); slow = np.full_like(fast, np.nan)
        for i, h in enumerate(H):
            kf = K.SlipKF(th, slip, L=L, obs=None); e = [[] for _ in hs]; o = D["ok"].reshape(-1, 3)[D["off"][i] // 6:][:D["nb"][i]]; g = D["tg"].reshape(-1, 3, 2)[D["off"][i] // 6:][:D["nb"][i]]
            for k in range(6 * D["nb"][i]):
                if k < len(h["t"]): kf.update(h["t"][k], h["Z"][k] if h["use"][k] else None, bool(h["use"][k]))
                if k % 6 == 0:
                    for j in np.flatnonzero(o[k // 6]): e[j].append(((np.array(kf.forecast(hs[j])[:2]) - g[k // 6, j]) ** 2).sum())
            slow[i] = [np.sqrt(np.mean(x)) if x else np.nan for x in e]
        print(f"{f}: largest difference between online filter and fast program {1000 * np.nanmax(np.abs(fast - slow)):.1e} mm; error with the numbers from simulator B: {np.round(1000 * np.nanmean(fast, 0), 1)} mm")
    print("straight on, no wall:", np.round(1000 * np.nanmean(straight(H, hs), 0), 1), "mm")
