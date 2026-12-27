"""Rehearsal of test25.py on OLD matches (2026) and on the step-0 match of 2025, which is used for nothing else.   rehearsal.py check TEMP [STEP0_LOG]     rehearsal.py whole TEMP"""
import sys; a = sys.argv[1:]; sys.argv = sys.argv[:1]
import test25 as Q, numpy as np, json, subprocess
from pathlib import Path
T, K, X, RD = Q.T, Q.K, Q.X, Q.RD; tmp = Path(a[1]); tmp.mkdir(parents=True, exist_ok=True); keep = sorted(p.stem for p in (T.OLD / "fits").glob("2026-*.npz")); ok = lambda n, x: print("ok  " if x else "BAD ", n, flush=True)
if a[0] == "check":
    H, cam, kind, info = Q.old_hits(tmp); Q.RD.glob = __import__("glob"); G, good = X.data("free"); same = lambda h, g: h["match"] == g["match"] and h["event"] == g["event"] and np.array_equal(h["Z"], g["Z"]) and np.array_equal(h["t"], g["t"])
    ok(f"the {len(H)} old hits are the same as in all earlier work ({(kind == 0).sum()} useful, {(kind == 1).sum()} slide, {(kind == 2).sum()} get faster)", len(H) == len(G) and all(map(same, H, G)) and np.array_equal(kind == 0, good)); ok("camera places are the same as before", np.array_equal(cam, X.cams(G))); ok(f"wall offset of 2026 from the same rule: {Q.offset(T.OLD, keep):.1f} mm (12 used)", abs(Q.offset(T.OLD, keep) - 12) < 1.0)
    L = json.loads(T.LOCKED.read_text()); D = RD.build(G[:90], Q.HS)[0]; D["cam"] = cam[:90]
    for v, n in (("none", "slip+mu"), ("roll", "roll+mu")): f = X.switch(v); on = L[n]["numbers"]; base = K.to_params(*K.start(f)[:2]) if hasattr(K, "start") else {}; e = 1000 * K.launch_rms({**base, **on}, D, RD.GEO, f.startswith("slip"), threads=1); print(f"     {n}: locked numbers in the extended program, 90 old hits: {np.nanmean(e, 0).round(2)} mm")
    P = Q.order(); print(f"     order: {len(P)} matches, {sum(s for _, s in P) / 1e9:.1f} GB, first 24: {sum(s for _, s in P[:24]) / 1e9:.1f} GB"); S = {}; n = 0
    while (i := Q.wanted(S, P)) is not None: S[T.key(P[i][0])] = dict(state="done", useful=12); n += 1
    x, y = Q.split(S, P); ok(f"rule for the matches, 12 hits each: {len(x)} for learning, {len(y)} for the test, {n} read", len(x) == 4 and len(y) == 20 and n == 24)
    S = {T.key(p): dict(state="done", useful=3) for p, _ in P}; x, y = Q.split(S, P); ok(f"few hits (3 each): {len(x)} for learning, {len(y)} for the test (all that are left)", len(x) == 14 and len(y) == len(P) - 14)
    if len(a) > 2:
        d = tmp / "step0"; (d / "fits").mkdir(parents=True, exist_ok=True); c = subprocess.run([sys.executable, "-I", "-B", T.__file__, "one", a[2], Q.STEP0, str(d)], capture_output=True, text=True); print("    ", c.stdout.strip().replace("\n", "\n     "), c.stderr[-300:]); H, cam, kind, _ = Q.hits(d, [Q.STEP0], 12.0, tmp / "step0_slide"); ok(f"step-0 match of 2025: {len(H)} hits, camera {cam.round(1).tolist()[:2]}, regular clock {[h['regular'] for h in H]}, pictures per second {[round(1 / np.median(np.diff(h['t']))) for h in H]}", all(h["regular"] for h in H))
else:
    P = keep[:5], keep[5:]; (H, c, k, _), *_ = Q.prepare(T.OLD, *P, tmp); Q.learn(H, c, k, tmp / "learned"); three = np.array([h["match"] in {x[8:] for x in keep[2:5]} for h in H]); Q.learn([h for h, x in zip(H, three) if x], c[three], k[three], tmp / "learned_2026", "stand-in for the second set: "); Q.evaluate(T.OLD, *P, tmp, tmp / "learned", tmp / "learned_2026")   # here "2026" = learned on matches 3 to 5 only
