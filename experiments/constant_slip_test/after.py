#!/usr/bin/env python3
"""Description of the evaluated test, AFTER the result (no new test, nothing is chosen): numbers for the text of the paper from the stored errors.
  Where does the lead come from?  Launches with at least one scored forecast of the class "the ball slid at a later bounce" (locked_test.bounce_classes): their share of the launches and of the summed difference.
  Medians, and the launches in which our filter is much worse or much better.       Usage: python3 -B experiments/constant_slip_test/after.py dev|test"""
import json, sys
from pathlib import Path
import numpy as np
name = sys.argv[1]; R = Path(__file__).resolve().parents[2]; z = np.load(R / f"outputs/constant_slip_test/{name}/errors.npz"); q = {}
o, c, r, f = (z[f"all_real|{k}"][:, 1] for k in ("ours", "constant", "rolling", "forgets")); g = np.isfinite(o); later = z["class3|count"][:, 1] > 0; d = (o - c)[g]; l = later[g]
q["launches"], q["later"], q["share of launches"], q["share of the lead"] = int(g.sum()), int(l.sum()), 100 * l.mean(), 100 * d[l].sum() / d.sum(); B = np.random.default_rng(5).integers(0, len(d), (10000, len(d))); b = 100 * (d * l)[B].sum(1) / d[B].sum(1); q["interval"] = [float(x) for x in np.percentile(b, (2.5, 97.5))]
q["mean difference with"], q["mean difference without"] = float(d[l].mean()), float(d[~l].mean()); q["median"] = {k: float(np.median(v[g])) for k, v in (("ours", o), ("constant", c), ("rolling", r), ("forgets", f))}; q["more than 20 mm better"], q["more than 20 mm worse"] = int((d < -20).sum()), int((d > 20).sum())
print(f"{q['launches']} scored launches, {q['later']} ({q['share of launches']:.0f} %) with a forecast across a later bounce at which the ball slid; they give {q['share of the lead']:.0f} % of the lead over the constant slip [{q['interval'][0]:.0f}, {q['interval'][1]:.0f}]; mean difference there {q['mean difference with']:+.1f} mm, in the other launches {q['mean difference without']:+.1f} mm")
print("median error (mm):", ", ".join(f"{k} {v:.1f}" for k, v in q["median"].items()), f"| ours more than 20 mm better in {q['more than 20 mm better']}, more than 20 mm worse in {q['more than 20 mm worse']} launches"); (R / f"outputs/constant_slip_test/{name}/after.json").write_text(json.dumps(q, indent=1))
