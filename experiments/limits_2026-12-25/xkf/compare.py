"""Fairest comparison of the extended filter: all filters learned on the SAME 113 hits (90 normal + 23 free ones that still slide or get faster), one match left out.  Reads outputs/limits/xkf/real_table.npz (table.py real).
compare.py [VARIANT]: against the known filters.   compare.py rule: every addition with and without the others (keep-rule of the plan)."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
ARG = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn as LE, numpy as np
from real_learn import interval
from scipy.stats import wilcoxon
Z = np.load(LE.OUT / "real_table.npz"); C = np.load(LE.OUT / "clean.npz"); m, normal, a = Z["match"], Z["normal"], Z["a"]; ok = C["free"] & ~(C["kink_after"] > 15); H, _ = LE.data("both"); v = np.array([abs(h["speed"]) for h in H])
P = {"90 normal hits": normal, "   slower than 1.5 m/s": normal & (v < 1.5), "   faster than 1.5 m/s": normal & (v >= 1.5), "19 free balls that still slide": ~normal & (a <= -1) & ok, "all 113 free or normal hits": normal | ok}
def row(x, y, s, k):
    d = x[s, k] - y[s, k]; q = np.isfinite(d); lo, hi = interval(d[q], m[s][q]); M = [d[q][m[s][q] == u].mean() for u in sorted(set(m[s][q]))]; return f"{d[q].mean():+6.1f} [{lo:+6.1f}, {hi:+6.1f}]  better in {int((d[q] < 0).sum()):3d} of {q.sum():3d} hits, {sum(z < 0 for z in M)} of {len(M)} matches, p {wilcoxon(d[q], alternative='less').pvalue:.1e}"
new = ARG[0] if ARG else "hop+bank"
if new == "rule":
    have = [k.split("|")[1] for k in Z.files if k.startswith("free|")]; print("Forecast 0.5 s ahead (mm), all learned on the same 113 hits: with the addition against without it")
    for x, y in (("hop", "none"), ("bank", "none"), ("grip", "none"), ("kap", "none"), ("roll+hop", "roll"), ("hop+bank", "bank"), ("hop+bank", "hop"), ("hop+bank+lam", "hop+bank"), ("hop+bank+freeze", "hop+bank"), ("hop+bank+freeze", "hop"), ("hop+bank+freeze+lam", "hop+bank+freeze"), ("hop+bank+freeze+fast", "hop+bank+freeze")):
        if x in have and y in have:
            print(f"{x} against {y}")
            for n, s in P.items(): print(f"      {n:32s} {np.nanmean(Z['free|' + y][s, 1]):6.1f} -> {np.nanmean(Z['free|' + x][s, 1]):6.1f}   {row(Z['free|' + x], Z['free|' + y], s, 1)}")
    sys.exit()
for k, t in ((1, "0.5 s"), (0, "0.2 s"), (2, "1.0 s")):
    print(f"\nForecast {t} ahead (mm), extended filter = {new}, learned on 113 hits")
    for n, s in P.items():
        e = Z["free|" + new]; print(f"{n:32s} extended {np.nanmean(e[s, k]):6.1f}")
        for r, name in (("free|none", "our filter, same hits"), ("normal|none", "our filter, 90 hits (paper)"), ("free|roll+hop", "rolling filter + hop, same hits"), ("free|roll", "rolling filter, same hits"), ("normal|roll", "rolling filter, 90 hits (paper)")): print(f"      against {name:34s} {np.nanmean(Z[r][s, k]):6.1f}   {row(e, Z[r], s, k)}")
        if k != 1 and n.startswith("90"): break
