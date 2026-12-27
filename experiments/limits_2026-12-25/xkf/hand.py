"""Remedies for the switching belief, set by hand (nothing learned): evidence after a bounce counts less (tb), old evidence is forgotten (fg), third start with backspin (sh3), fast balls were probably kicked (bv).
Numbers of hop+bank, learned on the other matches.  Error 0.5 s ahead (mm)."""
import sys, json, glob; sys.dont_write_bytecode = True
from pathlib import Path
A = sys.argv[1:]; sys.argv = sys.argv[:1]; HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import learn as LE, numpy as np
from real_data import build, GEO
K = LE.K; assert "xkf" in K.__file__; H, normal = LE.data("free"); FO, m = LE.folds(H); Hb, nb = LE.data("both"); X = np.load(LE.SLIDE / "errors.npz")["a"]; key = lambda h: (h["match"], h["event"]); al = {key(h): x for h, x in zip([h for h, n in zip(Hb, nb) if not n], X)}
a = np.array([0 if n else al[key(h)] for h, n in zip(H, normal)]); sl = ~normal & (a <= -1); v = np.array([abs(h["speed"]) for h in H]); D = build(H, (.5,))[0]; D["cam"] = LE.cams(H); de = np.array(["Delft_Mercurians-vs-ITA" in x for x in m])
best = lambda x, i: min((json.loads(Path(p).read_text()) for p in glob.glob(str(LE.OUT / "real_free" / f"{x}_fold{i}_s?.json"))), key=lambda r: r["train_mm"])["numbers"]
N = {(x, i): best(x, i) for x in ("hop+bank", "roll+hop") for i in FO}
def err(x="hop+bank", D=D, M=K, **ch):
    e = np.full(len(H), np.nan)
    for i, q in FO.items(): b = N[x, i]; e[q] = 1000 * M.launch_rms({**b, **{k: (f(b[k]) if callable(f) else f) for k, f in ch.items()}}, D, GEO, not x.startswith("roll"), ids=q)[:, 0]
    return e
def f(t, e): print(f"{t:46s}{e[normal].mean():10.1f}{e[normal & (v >= 1.5)].mean():9.1f}{e[sl].mean():11.1f}{e[sl & de].mean():18.1f}{e[sl & ~de].mean():10.1f}", flush=True)
if __name__ == "__main__":
    if "same" in A:
        # (the comparison with the program before the change was made on 2026-12-25 at 23:47: difference 0.0 mm, logs/limits_xkf_hand.log)
        on = np.isin(K.NAMES, K.active(True, True, False) + ["tb", "fg", "sh2", "sh3", "bv", "cn", "b0", "b1", "hop", "ef"]); [K.SPEC.__setitem__(n, (*K.SPEC[n][:4], "slip")) for n in ("tb", "fg", "sh2", "sh3", "bv")]; on &= ~np.isin(K.NAMES, ["s_m", "lam", "kap", "grip", "vb", "pb"]); ids = np.r_[np.flatnonzero(sl)[:6], np.flatnonzero(normal)[:6]]
        th = K.default(True, True, False) | N["hop+bank", "3"] | dict(tb=.06, fg=1.5, sh2=.45, sh3=1.2, bv=.2, s0=.2, mu_w=.7, cn=.3); th.update({n: 0. for n in ("s_m", "lam", "kap", "grip", "vb", "pb")}); vec = K.to_vec(th); l, g = K.loss_grad(vec, on, D, GEO, True, ids=ids); w = 0; print(int(on.sum()), "numbers")
        for i in np.flatnonzero(on):
            d = []
            for h in (1e-5, 1e-6): u, z = vec.copy(), vec.copy(); u[i] += h; z[i] -= h; d.append((K.loss_grad(u, on, D, GEO, True, ids=ids)[0] - K.loss_grad(z, on, D, GEO, True, ids=ids)[0]) / (2 * h))
            r = min(abs(x - g[i]) for x in d) / max(1e-6, abs(g[i])); w = max(w, r); K.NAMES[i] in ("tb", "fg", "sh2", "sh3", "bv", "cn") and print(f"   {K.NAMES[i]:5s} exact {g[i]:+.6e}  differences {d[0]:+.6e} {d[1]:+.6e}  {r:.1e}")
        print(f"largest relative difference {w:.1e}")
    print(f"{'':46s}{'90 normal':>10s}{'36 fast':>9s}{'19 sliding':>11s}{'(11 of one match,':>18s}{'8 others)':>10s}"); f("rolling + hop", err("roll+hop")); f("hop+bank, as learned", err())
    for t, c in (("tb 0.03", dict(tb=.03)), ("tb 0.1", dict(tb=.1)), ("tb 0.3", dict(tb=.3)), ("tb 1", dict(tb=1.)), ("fg 1", dict(fg=1.)), ("fg 3", dict(fg=3.)), ("fg 10", dict(fg=10.)), ("cn x 3", dict(cn=lambda z: 3 * z)), ("cn x 10", dict(cn=lambda z: 10 * z)), ("cn x 30", dict(cn=lambda z: 30 * z)), ("sh3 1.2", dict(sh3=1.2)), ("sh3 1.4", dict(sh3=1.4)), ("bv 0.5", dict(bv=.5)), ("bv 1.5", dict(bv=1.5)), ("tb 0.1, sh3 1.2", dict(tb=.1, sh3=1.2)), ("tb 0.3, bv 1", dict(tb=.3, bv=1.)), ("tb 0.3, bv 1, sh3 1.2", dict(tb=.3, bv=1., sh3=1.2)), ("cn x 10, tb 0.1", dict(cn=lambda z: 10 * z, tb=.1))): f("   " + t, err(**c))
