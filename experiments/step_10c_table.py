#!/usr/bin/env python3
"""Step 3 (docs/step3_design.md): tables, effect of each switch and the checkpoint rule from the files of step_10b_learn.py.

For every filter the start with the lowest TRAINING error is used.  Validation is used only to pick the best filter of each law.
--test shows the development-test launches instead of the validation launches (for the report and the checkpoint only, never for a choice).
Intervals: 95 % percentile bootstrap over launches of the paired difference (10,000 resamples, fixed seed).
Checkpoint (fixed 2026-12-23, before any result): on C, the best slip filter minus the best rolling filter at 0.5 s has its whole interval below
zero in BOTH 'ideal' and 'all_real'.  'Best' = lowest validation error.

  python3 experiments/step_10c_table.py [--test] [--effects] [--tag smoke]
--effects: what every part brings INSIDE each motion law (friction = mean over with/without +E; restitution = on top of +mu), and slip+mu against roll+mu.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "experiments"))
FILTERS = [law + "+mu" * m + "+E" * e for law in ("roll", "slip") for m in (0, 1) for e in (0, 1)]
CONDS = ["ideal", "noise", "all_real", "all_plane", "dropout_silent_noisy"]


def boot(d, seed=20261223):
    d = d[np.isfinite(d)]; r = np.random.default_rng(seed); b = d[r.integers(0, len(d), (10000, len(d)))].mean(1); return d.mean(), *np.percentile(b, (2.5, 97.5))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--test", action="store_true"); ap.add_argument("--effects", action="store_true"); ap.add_argument("--tag", default=""); a = ap.parse_args(); base = root / "outputs" / ("step3" + (f"_{a.tag}" if a.tag else ""))
    out = {}; part = "test_mm" if a.test else "val_mm"; name = "development-test" if a.test else "validation"
    for s in "ABC":
        T = {}
        for c in CONDS:
            for f in FILTERS:
                R = [json.loads(p.read_text()) for p in sorted((base / f"{s}_{c}").glob(f"{f}_s?.json"))]
                if R: T[c, f] = (min(R, key=lambda r: r["train_error"]), [np.nanmean(np.array(r["val_mm"])[:, 1]) for r in R], [1000 * r["train_error"] for r in R])
        if not T: continue
        print(f"\nSet {s}, mean error in mm on the {name} launches, start with the lowest training error; h0.5 (h0.2 / h1.0)")
        have = [c for c in CONDS if any((c, f) in T for f in FILTERS)]; print("  " + "filter".ljust(10) + "".join(c[:20].rjust(24) for c in have))
        for f in FILTERS:
            q = [np.nanmean(np.array(T[c, f][0][part]), 0) if (c, f) in T else None for c in have]; print("  " + f.ljust(10) + "".join(("-" if x is None else f"{x[1]:.1f} ({x[0]:.1f} / {x[2]:.1f})").rjust(24) for x in q))
        for k, n in ((2, "training"), (1, "validation")):
            w = [max(x[k]) - min(x[k]) for x in T.values() if len(x[k]) > 1]
            if w: print(f"  spread between starts (max - min, {n} h0.5): median {np.median(w):.2f}, largest {max(w):.2f} mm")
        for c in have:
            if not all((c, f) in T for f in FILTERS): continue
            e = {f: np.array(T[c, f][0][part])[:, 1] for f in FILTERS}; best = {law: min((f for f in FILTERS if f.startswith(law)), key=lambda f: np.nanmean(np.array(T[c, f][0]["val_mm"])[:, 1])) for law in ("roll", "slip")}
            d = boot(e[best["slip"]] - e[best["roll"]]); out[f"{s} {c}"] = dict(best=best, slip_minus_roll=d, part=name)
            M = np.stack([e[f] for f in FILTERS]).reshape(2, 2, 2, -1); sw = [boot((M[1] - M[0]).mean((0, 1))), boot((M[:, 1] - M[:, 0]).mean((0, 1))), boot((M[:, :, 1] - M[:, :, 0]).mean((0, 1)))]
            print(f"  {c:21s} {best['slip']} - {best['roll']}: {d[0]:+.1f} mm [{d[1]:+.1f}, {d[2]:+.1f}] | mean effect of the law {sw[0][0]:+.1f} [{sw[0][1]:+.1f}, {sw[0][2]:+.1f}], "
                  f"friction {sw[1][0]:+.1f} [{sw[1][1]:+.1f}, {sw[1][2]:+.1f}], restitution {sw[2][0]:+.1f} [{sw[2][1]:+.1f}, {sw[2][2]:+.1f}]")
        if a.effects:
            f = lambda d: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*boot(d)); print(f"  Set {s}, inside each law:".ljust(28) + "".join(n.rjust(24) for n in ("slip+mu - roll+mu", "friction, rolling law", "friction, slip law", "restitution on roll+mu", "restitution on slip+mu")) + "   slip+mu better in")
            for c in have:
                if not all((c, x) in T for x in FILTERS): continue
                e = {x: np.array(T[c, x][0][part])[:, 1] for x in FILTERS}; mu = {law: np.mean([e[f"{law}+mu{x}"] - e[f"{law}{x}"] for x in ("", "+E")], 0) for law in ("roll", "slip")}; d = e["slip+mu"] - e["roll+mu"]
                print("  " + c.ljust(26) + "".join(f(x).rjust(24) for x in (d, mu["roll"], mu["slip"], e["roll+mu+E"] - e["roll+mu"], e["slip+mu+E"] - e["slip+mu"])) + f"   {(d < 0).sum()} of {np.isfinite(d).sum()}")
    k = [out.get(f"C {c}") for c in ("ideal", "all_real")]
    if a.test and all(k): print(f"\nCHECKPOINT on C: {'PASSED' if all(x['slip_minus_roll'][2] < 0 for x in k) else 'FAILED'}")
    elif a.test: print("\nCHECKPOINT on C: not possible yet (needs all 8 filters in 'ideal' and 'all_real')")
    if out: (base / f"summary_{'test' if a.test else 'val'}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
