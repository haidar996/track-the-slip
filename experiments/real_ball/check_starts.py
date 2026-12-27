"""Do the results depend on the start values of the hop speed? All useful hits again with start values 0.15 and 0.60 instead of 0.05 and 0.32."""
import sys, glob, os; sys.path.insert(0, "/home/haidar/.local/lib/python3.10/site-packages"); sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, all_hits as h
h.HOP = (0.15, 0.60); a, b = [], []
for f in sorted(glob.glob(sys.argv[1] + "/2026-*.npz")):
    old = np.load(sys.argv[1] + "/fits/" + os.path.basename(f))["M"]; new = h.views(f, 0)[0]
    if len(old): u = old[:, h.KEYS.index("useful")] == 1; a.append(old[u]); b.append(new[u])
a, b = np.concatenate(a), np.concatenate(b); c = {k: i for i, k in enumerate(h.KEYS)}; q = lambda x: np.round(np.percentile(x, [25, 50, 75]), 3)
print(f"{len(a)} views of useful hits, both start sets. 25 / 50 / 75 %:"); [print(f"   {t:34s} {q(a[:, c[k]])}  ->  {q(b[:, c[k]])}") for k, t in (("e1", "error rolls at once [mm]"), ("e2", "error slides, then rolls [mm]"), ("out", "right after"), ("roll", "rolling again"))]
print("   second law better:", (a[:, c["e2"]] < a[:, c["e1"]]).sum(), "->", (b[:, c["e2"]] < b[:, c["e1"]]).sum())
for lo, hi in ((600, 1000), (1000, 1500), (1500, 9000)): s = (a[:, c["vn"]] >= lo) & (a[:, c["vn"]] < hi); d = np.abs(a[s, c["hop"]] - b[s, c["hop"]]); print(f"   hop speed / speed before, {lo / 1000} to {hi / 1000} m/s ({s.sum()}): {q(a[s, c['hop']])} -> {q(b[s, c['hop']])}, changed by more than 0.05 in {(d > .05).sum()}")
