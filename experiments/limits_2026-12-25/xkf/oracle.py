"""How good could the filter be on balls that still slide before the wall, if it knew the right start?  (diagnosis, nothing is learned here)
Numbers of our filter + hop (learned on the other matches); ONE start, set by hand: share of sliding 0 = rolls, 1 = no spin, more than 1 = spins backwards.  Error 0.5 s ahead (mm).
'best in hindsight' = for every ball the share with the smallest error: a limit that no real filter can reach."""
import sys, json, glob; sys.dont_write_bytecode = True
from pathlib import Path
sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn as LE, numpy as np
from real_data import build, GEO
K = LE.K; H, normal = LE.data("free"); X = np.load(LE.SLIDE / "errors.npz")["a"]; Hb, nb = LE.data("both"); key = lambda h: (h["match"], h["event"]); al = {key(h): x for h, x in zip([h for h, n in zip(Hb, nb) if not n], X)}
a = np.array([0 if n else al[key(h)] for h, n in zip(H, normal)]); sl = ~normal & (a <= -1); D = build(H, (.5,))[0]; D["cam"] = LE.cams(H); FO, m = LE.folds(H); v0 = np.array([np.hypot(*np.polyfit(h["td"][:8], h["xd"][:8], 1)[0]) for h in H])
best = lambda x, i: min((json.loads(Path(p).read_text()) for p in glob.glob(str(LE.OUT / "real_free" / f"{x}_fold{i}_s?.json"))), key=lambda r: r["train_mm"])["numbers"]
def err(x, **ch): e = np.full(len(H), np.nan); [e.__setitem__(q, 1000 * K.launch_rms({**best(x, i), **ch}, D, GEO, not x.startswith("roll"), ids=q)[:, 0]) for i, q in FO.items()]; return e
S = (0, .25, .5, .75, 1, 1.25, 1.5, 1.75); print("learned numbers of the three starts and of the hop (8 folds):")
for n in ("cn", "b0", "b1", "s0", "mu_s", "mu_w", "sigma", "q_w", "sig_w", "hop", "ef"): print(f"  {n:6s}" + " ".join(f"{best('hop+bank', i)[n]:8.3f}" for i in FO))
base = {x: err(x) for x in ("roll", "roll+hop", "none", "hop", "bank", "hop+bank")}; E = {}
for s0 in (None, .15): E[s0] = np.array([err("hop", s_m=s, **({} if s0 is None else dict(s0=s0))) for s in S])
print(f"\n{'':44s}{'19 sliding':>12s}{'90 normal':>12s}"); f = lambda t, e: print(f"{t:44s}{e[sl].mean():12.1f}{e[normal].mean():12.1f}")
for x, e in base.items(): f(x, e)
for s0, M in E.items():
    print(f"our filter + hop, one start set by hand, s0 {'as learned' if s0 is None else s0}"); [f(f"   share of sliding {s}", M[k]) for k, s in enumerate(S)]; f("   best in hindsight, shares 0 to 1", M[:5].min(0)); f("   best in hindsight, all shares", M.min(0))
M = E[None]; print("\nevery sliding ball: speed at the start, braking, begin | roll+hop, hop, hop+bank | shares " + " ".join(map(str, S)))
for i in np.flatnonzero(sl)[np.argsort(-base["hop+bank"][sl])]: print(f"{H[i]['match'][11:34]:24s}{v0[i]:5.1f}{a[i]:6.1f}{H[i]['td'][0]:6.2f} |{base['roll+hop'][i]:6.0f}{base['hop'][i]:6.0f}{base['hop+bank'][i]:6.0f} |" + "".join(f"{x:6.0f}" for x in M[:, i]) + f"   best {S[int(M[:, i].argmin())]}")
