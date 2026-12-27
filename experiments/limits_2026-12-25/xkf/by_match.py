"""Learned filters, sliding balls match by match, and without the match that has 11 of the 19 (numbers learned on the other matches; real_table.npz)."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn as LE, numpy as np
from real_learn import interval
Z = np.load(LE.OUT / "real_table.npz"); C = np.load(LE.OUT / "clean.npz"); m, normal, a = Z["match"], Z["normal"], Z["a"]; s = ~normal & (a <= -1) & C["free"] & ~(C["kink_after"] > 15); E = {n: Z[k][:, 1] for n, k in (("paper filter", "normal|none"), ("rolling + hop", "free|roll+hop"), ("hop + bank", "free|hop+bank"), ("frozen", "free|hop+bank+freeze"))}
if "free|hop+bank+freeze+lam" in Z.files: E["frozen + lam"] = Z["free|hop+bank+freeze+lam"][:, 1]
print(f"{'error 0.5 s ahead (mm)':50s} n " + "".join(f"{k:>15s}" for k in E)); show = lambda t, q: print(f"{t:48s}{q.sum():4d}" + "".join(f"{e[q].mean():15.1f}" for e in E.values()))
for u in sorted(set(m[s])): show(u[17:62], s & (m == u))
big = np.array(["ITAndroids" in u for u in m]); show("all sliding balls", s); show("without the match with 11 balls", s & ~big); q = s & ~big
for n in list(E)[3:]:
    for r in ("rolling + hop", "hop + bank"): d = E[n][q] - E[r][q]; print(f"{n} against {r}, without the big match: {d.mean():+.1f} mm, better in {(d < 0).sum()} of {q.sum()} balls and {sum((E[n] - E[r])[q & (m == u)].mean() < 0 for u in sorted(set(m[q])))} of {len(set(m[q]))} matches")
