"""Where does the 0.64 mm difference between the fast program and the online filter come from?  Reads only; the result files are not touched."""
import sys, json
import numpy as np
sys.path[:0] = ["experiments/real_ball", "experiments", "."]; import real_test as T, real_data as RD, slipkf as K, immkf as I
Q = json.loads(T.LOCKED.read_text()); H = RD.load_hits(T.NEW); z = np.load(T.NEW / "result.npz"); D, when = RD.build(H, (0.2, 0.5, 1.0)); show = 0
for f in ("roll+mu", "slip+mu", "imm"):
    diff = np.zeros(len(H)); E = z["E|" + f]
    for i, h in enumerate(H): diff[i] = np.nanmax(np.abs(T.online([h], {f: Q[f]}, {f: E[i:i + 1]}) if True else 0))
    bad = np.flatnonzero(diff > 1e-6); print(f"{f:8s} hits with a difference above 1e-6 mm: {len(bad)} of {len(H)}; largest {diff.max():.2g} mm; matches: {sorted({H[i]['match'][:16] for i in bad})}")
    for i in bad[:6]: t = H[i]["td"]; g = np.diff(t); print(f"      hit {i}: difference {diff[i]:.3f} mm, error {E[i, 1]:.1f} mm, longest gap between pictures {1000 * g.max():.1f} ms, usual step {1000 * np.median(g):.2f} ms, gaps above 20 ms: {(g > 0.02).sum()}")
allg = [1000 * np.diff(h["td"]).max() for h in H]; med = [1000 * np.median(np.diff(h["td"])) for h in H]; print("usual step between pictures, all hits (ms):", np.unique(np.round(med, 2), return_counts=True)); print("hits with a gap above 20 ms:", sum(a > 20 for a in allg), "; longest gaps:", np.round(sorted(allg)[-8:], 1))
