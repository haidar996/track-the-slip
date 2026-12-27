#!/usr/bin/env python3
"""Step 5: how many training launches are needed?  Learned on B with 25 / 50 / 100 launches (5 random subsets) or all 350 (3 seeds for the networks), tested on the
development-test launches of C and B; 0.5 s error in mm.
  filters    step_13b_learn_variants.py n25,n50,n100 and step_10b_learn.py
  networks   residual learner step_11f_residual.py --few n (the filter under it is learned on the same few launches); KalmanNet step_11h_knet_few.py
Usage: python3 experiments/step_12c_few_launches.py [all_real]    Output: table, outputs/step5_few_<condition>.json"""
import json, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
cond = sys.argv[1] if len(sys.argv) > 1 else "all_real"; sys.argv = sys.argv[:1]
import step_11e_evaluate_all as EV
from step_10c_table import boot
L, K, R = EV.L, EV.K, EV.R; METHODS = ("roll+mu", "slip+mu", "knet", "res(roll+mu)", "res(slip+mu)"); out = {}


def errors(n, m, D, recs):
    """[run][launch] 0.5 s errors of method m learned on n launches."""
    if m == "knet":
        if n == 350: F = [(p, *EV.knet_law("B", cond, m, k)[:2]) for k, p in enumerate(EV.files("B", cond, m))]
        else: F = [(p, *(json.loads(p.with_name(f"{cond}.json").read_text())[x] for x in "cE")) for p in sorted((root / "outputs" / "step5_knet").glob(f"n{n}_s?/knet_{cond}.pt"))]
        return [EV.launch_error(EV.kalmannet(p, c, E, recs, D), D)[:, 1] for p, c, E in F]
    b = m[4:-1] if m.startswith("res") else m
    if m == b:
        if n == 350: return [1000 * K.launch_rms(EV.learned_filter("B", cond, b), D, L.GEO, L.FILTERS[b][0])[:, 1]]
        return [1000 * K.launch_rms(json.loads(p.read_text())["numbers"], D, L.GEO, L.FILTERS[b][0])[:, 1] for p in sorted((root / "outputs" / "step6_learn" / f"n{n}" / f"B_{cond}").glob(f"{b}_s?.json"))]
    return [EV.launch_error(R.predict(p, recs, D)[0], D)[:, 1] for p in sorted((root / "outputs" / "step4_residual").glob(f"B_{cond}_{b}" + (f"_n{n}" if n != 350 else "") + "_s?.pt"))]


for test in "CB":
    recs = R.records(test, cond, L.SPLIT["test"]); D = K.make_data(recs, L.HS3, L.prepare); E = {(n, m): np.array(errors(n, m, D, recs)) for n in (25, 50, 100, 350) for m in METHODS}
    print(f"\nLearned on B, tested on {test} (development test), {cond}, 0.5 s error in mm: mean +- standard deviation of the runs\n  launches" + "".join(m.rjust(18) for m in METHODS) + "    slip+mu - roll+mu            res(roll+mu) - slip+mu")
    for n in (25, 50, 100, 350):
        f = lambda e: "-" if not len(e) else f"{np.nanmean(e):.1f}" + (f" +-{np.nanmean(e, 1).std(ddof=1):.1f}" if len(e) > 1 else ""); d = lambda a, b: "" if not (len(E[n, a]) and len(E[n, b])) else "{:+.1f} [{:+.1f}, {:+.1f}]".format(*boot(np.nanmean(E[n, a], 0) - np.nanmean(E[n, b], 0)))
        print(f"  {n:8d}" + "".join(f(E[n, m]).rjust(18) for m in METHODS) + "    " + d("slip+mu", "roll+mu").ljust(26) + "   " + d("res(roll+mu)", "slip+mu"), flush=True); out[f"{test}_{n}"] = {m: E[n, m].tolist() for m in METHODS}
(root / "outputs" / f"step5_few_{cond}.json").write_text(json.dumps(out))
