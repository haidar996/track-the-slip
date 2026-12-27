"""Only OLD matches. Hits that were left out ONLY because the ball still slides before the wall. No learning: the start numbers of our filter are changed by hand, to see if a better start could help at all."""
import sys, json, glob; sys.dont_write_bytecode = True
R = str(__import__('pathlib').Path(__file__).resolve().parents[2]); sys.path[:0] = [R + "/experiments/real_ball", R + "/experiments", R]
import numpy as np
from pathlib import Path
from real_data import load_hits, build, GEO
import slipkf as K
from real_learn import interval, folds
tmp = Path(sys.argv[1]); z = np.load(tmp / "errors.npz"); a = z["a"]; H = load_hits(tmp); D = build(H, (0.2, 0.5, 1.0))[0]; m = np.array([h["match"] for h in H]); G = load_hits(); DG = build(G, (0.5,))[0]; mg = np.array([h["match"] for h in G]); fold = {}
for i, te in folds(G).items():
    if i != "all": fold[G[te[0]]["match"]] = i
best = lambda f, i: min((json.loads(Path(x).read_text()) for x in glob.glob(f"{R}/outputs/real_ball/learned_v2/{f}_fold{i}_s?.json")), key=lambda r: r["train_error"])["numbers"]
def run(f, over, H=H, D=D, m=m):
    e = np.full(len(H), np.nan); j = 1 if D is not DG else 0
    for u in set(m): te = np.flatnonzero(m == u); e[te] = 1000 * K.launch_rms(best(f, fold.get(u, "all")) | over, D, GEO, f.startswith("slip"), ids=te, threads=1)[:, j]
    return e
brake = a <= -1; r0 = run("roll+mu", {}); print(f"{len(H)} left-out old hits, {brake.sum()} of them still brake hard (they slide).  roll+mu {np.nanmean(r0[brake]):.1f} mm on these;  normal 90 hits: roll+mu {np.nanmean(run('roll+mu', {}, G, DG, mg)):.1f}")
print("start: mean and uncertainty of the slip share | error on sliding balls | on the normal 90 hits"); 
for sm, s0 in [(None, None), (0., .1), (0., .5), (.25, .5), (.5, .25), (.5, .5), (.75, .25), (.75, .5), (1., .1), (1., .25), (1., .5), (1., 1.)]:
    o = {} if sm is None else dict(s_m=sm, s0=s0); e = run("slip+mu", o); d = (e - r0)[brake]; lo, hi = interval(d, m[brake]); print(f"   {'learned' if sm is None else f'{sm:.2f} +- {s0:.2f}':14s} {np.nanmean(e[brake]):6.1f}  against rolling {d.mean():+6.1f} [{lo:+.1f}, {hi:+.1f}] | {np.nanmean(run('slip+mu', o, G, DG, mg)):6.1f}")
