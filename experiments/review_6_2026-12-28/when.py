"""Review 6: four questions about the real balls that a committee can ask.  Analyses AFTER the tests on known hits: no test, nothing is chosen with them, published constants, no learning.
Written before the first run (2026-12-28):
  WHEN   Error 0.5 s ahead against the time at which the forecast is made (0 = the hit), in windows of 0.1 s, for the rolling filter, the constant slip and the slip filter.  Shown: every window that has at least half of the hits of the event.
         Interval of slip minus rolling: bootstrap over whole matches.
  WHY    The slip filter also leads BEFORE the hit, where the ball only rolls and both filters use the same law.  Guess: the rolling filter has one deceleration and one noise for two different motions (rolling, sliding after the hit) and learned
         a compromise.  Test: rolling filter with its own constants, but (a) the rolling friction (a0, k, s_l, q_mu), (b) the noise (sigma, q), (c) both of the slip filter.  If the guess is right, the error before the hit falls to about
         that of the slip filter, and the error after the hit does not get better.  If not, the guess is wrong and the paper must not say it.
  ANGLE  Does the lead exist for head-on and for oblique hits?  Angle between path and normal of the wall in the last 0.2 s before the hit: below 20, 20 to 45, above 45 degrees (fixed before the run).
  CLOCK  The published numbers use picture times that were straightened with a line through ALL pictures of a recording.  A robot knows only earlier pictures.  Same filters with (a) a line through earlier pictures only, (b) the raw times.
         The truth always uses the complete line.  Everything is reported, whatever comes out.
Run from ball_estimation/ (one event per call, both can run side by side): python3 -W ignore -B experiments/review_6_2026-12-28/when.py 2025|2026 [rest|clock]
Corrected after the first run (it stopped at CLOCK 2025): in recordings with irregular picture numbers the published program never straightened the times; these recordings now keep their times in all three versions."""
import sys, json, glob; sys.dont_write_bytecode = True; YEAR = sys.argv[1]; PART = sys.argv[2] if len(sys.argv) > 2 else "all"; sys.argv = sys.argv[:1]
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "experiments/review_2026-12-27/constant_slip")); import slipkf as K; assert "constant_slip" in K.__file__
sys.path[:0] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import numpy as np, real_data as RD, real_test as T
assert RD.K is K; read = lambda p: json.loads(Path(p).read_text()); Y5 = R / "outputs/real_ball_2025"; best = lambda f, k: {a: b for a, b in min((read(f.format(j)) for j in range(3)), key=lambda r: r[k])["numbers"].items() if a in K.SPEC}


class names:
    def __init__(s, keep): s.keep = keep
    def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(s.keep) if (Path(p).parent / f"{k}.npz").exists()]


J = read(Y5 / "result.json")
if YEAR == "2026": RD.OFFSET, FOLDER = 12.0, T.NEW; q = read(T.LOCKED); TH = {"rolling": q["roll+mu"]["numbers"], "slip": q["slip+mu"]["numbers"]}
else: RD.OFFSET, RD.glob, FOLDER = J["offset_mm"], names(J["test_matches"]), Y5; TH = {"rolling": best(str(Y5 / "learned/roll_s{}.json"), "train_mm"), "slip": best(str(Y5 / "learned/none_s{}.json"), "train_mm")}
TH["constant"] = best(str(R / f"outputs/review_constant_slip/constant_{YEAR}_s{{}}.json"), "train_mm")
line = RD.clock; H = RD.load_hits(FOLDER); m = np.array([h["match"] for h in H]); RD.clock = lambda k, t: t; RAW = RD.load_hits(FOLDER); RD.clock = line; assert [h["match"] for h in RAW] == list(m)


def err(th, D, kind): K._core.slipkf_mode(1 if kind == "constant" else 0); return 1000 * K.launch_rms(th, D, RD.GEO, kind != "rolling", threads=1)[:, 0]


D, when = RD.build(H, (0.5,)); at, hit = np.concatenate(when), np.repeat(np.arange(len(H)), D["nb"]); z = np.load(FOLDER / "result.npz", allow_pickle=True); u = slice(None) if YEAR == "2026" else z["kind"] == 0


def window(D, a, b): o = D["ok"].reshape(-1, 1) * ((at >= a) & (at < b))[:, None]; return D | dict(ok=np.ascontiguousarray(o.ravel() if D["ok"].ndim == 1 else o, np.uint8), count=np.bincount(hit, o[:, 0], len(H)).astype(int)[:, None])


E = {k: err(TH[k], D, k) for k in TH}
for k, n in (("rolling", "roll+mu" if YEAR == "2026" else "rolling"), ("slip", "slip+mu" if YEAR == "2026" else "ours")): d = np.nanmax(np.abs(E[k] - z[f"E|{n}"][u][:, 1])); assert d < 1e-6, (k, d)
print(f"REAL BALLS {YEAR}: {len(H)} hits, {len(set(m))} matches; published errors reproduced; mean 0.5 s ahead: " + ", ".join(f"{k} {np.nanmean(v):.1f}" for k, v in E.items()) + " mm"); out = dict(match=m)

if PART != "clock":
    print("\nWHEN: forecast made (s after the hit), hits, mean error rolling / constant slip / slip, slip minus rolling [95 %]"); W = np.round(np.arange(-0.9, 0.75, 0.1), 1); rows = []
    for a in W:
        d = window(D, a, a + 0.1); e = {k: err(TH[k], d, k) for k in ("rolling", "constant", "slip")}; n = int(np.isfinite(e["slip"]).sum())
        if n < len(H) / 2: continue
        c = T.compare(e["slip"], e["rolling"], m); f = T.compare(e["slip"], e["constant"], m); rows.append([a + .05, n, *(np.nanmean(e[k]) for k in ("rolling", "constant", "slip")), c["difference"], c["low"], c["high"], f["difference"], f["low"], f["high"]]); print(f"  {a:+.1f} to {a + .1:+.1f}  {n:3d}   {rows[-1][2]:6.1f} {rows[-1][3]:6.1f} {rows[-1][4]:6.1f}   {c['difference']:+6.1f} [{c['low']:+.1f}, {c['high']:+.1f}]    against constant slip {f['difference']:+.1f} [{f['low']:+.1f}, {f['high']:+.1f}]")
    out["when"] = np.array(rows)

    print("\nWHY: rolling deceleration a0 (1 + k v) at 1.5 m/s: " + ", ".join(f"{k} {TH[k]['a0'] * (1 + 1.5 * TH[k]['k']):.3f}" for k in ("rolling", "slip")) + " m/s2; noise q / sigma^2: " + ", ".join(f"{k} {TH[k]['q'] / TH[k]['sigma'] ** 2:.0f}" for k in ("rolling", "slip")))
    S = TH["slip"]; mix = {"rolling (published)": TH["rolling"], "(a) friction of the slip filter": TH["rolling"] | {k: S.get(k, 0) for k in ("a0", "k", "s_l", "q_mu")}, "(b) noise of the slip filter": TH["rolling"] | {k: S[k] for k in ("sigma", "q")}}; mix["(c) both"] = mix["(a) friction of the slip filter"] | {k: S[k] for k in ("sigma", "q")}
    P = [window(D, *w) for w in T.PARTS.values()]; print(f"  {'':34s}" + "  ".join(f"{k:>16s}" for k in T.PARTS) + "       all")
    for k, th in [*mix.items(), ("slip (published)", S)]: v = [np.nanmean(err(th, d, "slip" if k.startswith("slip") else "rolling")) for d in P] + [np.nanmean(err(th, D, "slip" if k.startswith("slip") else "rolling"))]; print(f"  {k:34s}" + "  ".join(f"{x:16.1f}" for x in v[:3]) + f"  {v[3]:8.1f}")

    print("\nANGLE to the normal of the wall: hits, matches, rolling / constant slip / slip, slip minus rolling"); g = []
    for h in H: s = (h["td"] < 0) & (h["td"] >= -0.2); g.append(np.degrees(np.arctan2(*np.abs([np.polyfit(h["td"][s], h["xd"][s, 1], 1)[0], np.polyfit(h["td"][s], h["xd"][s, 0], 1)[0]]))) if s.sum() > 3 else np.nan)
    g = out["angle"] = np.array(g)
    for a, b in ((0, 20), (20, 45), (45, 91)):
        s = (g >= a) & (g < b); c = T.compare(E["slip"][s], E["rolling"][s], m[s]); f = T.compare(E["slip"][s], E["constant"][s], m[s]); print(f"  {a:2d} to {min(b, 90)}  {c['hits']:3d} {c['matches']:3d}   {c['b']:6.1f} {f['b']:6.1f} {c['a']:6.1f}   {c['difference']:+.1f} [{c['low']:+.1f}, {c['high']:+.1f}], better in {c['hits_better']}; slip minus constant {f['difference']:+.1f} [{f['low']:+.1f}, {f['high']:+.1f}]")
    (R / "outputs/review_6").mkdir(exist_ok=True); np.savez_compressed(R / f"outputs/review_6/when_{YEAR}.npz", **out, **{f"E|{k}": v for k, v in E.items()})

if PART != "rest":
    print("\nCLOCK: rolling / slip, slip minus rolling")


    def earlier(k, t): v = t.copy(); v[5:] = [line(k[:j + 1], t[:j + 1])[-1] for j in range(5, len(k))]; return v


    def times(kind):
        G = []
        for h, r in zip(H, RAW):
                if not h["regular"]: G.append(h); continue
                k = np.flatnonzero(h["use"]); v = {"line": h["td"], "raw": r["td"]}.get(kind); v = earlier(k, r["td"]) if v is None else v; q = np.interp(np.arange(len(h["t"])), k, v); G.append(h | dict(t=np.maximum.accumulate(q + 1e-6 * np.arange(len(q)))))
        return G


    for name, kind in (("line through all pictures", "line"), ("line through earlier pictures only", "earlier"), ("raw times", "raw")):
        G = times(kind); d = RD.build(G, (0.5,))[0]; e = {k: err(TH[k], d, k) for k in ("rolling", "slip")}; c = T.compare(e["slip"], e["rolling"], m); dt = np.concatenate([x["t"] - h["t"] for x, h in zip(G, H)]); print(f"  {name:36s} {c['b']:6.1f} {c['a']:6.1f}   {c['difference']:+.1f} [{c['low']:+.1f}, {c['high']:+.1f}], better in {c['hits_better']} of {c['hits']} hits; times differ by {1000 * np.sqrt(np.mean(dt ** 2)):.2f} ms (RMS), at most {1000 * np.abs(dt).max():.1f} ms")
