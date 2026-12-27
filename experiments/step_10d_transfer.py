#!/usr/bin/env python3
"""Step 3: filters learned on one physics set, tested on the development-test launches of another one (the final test works this way: learned on B,
tested on C).  For each filter the start with the lowest training error; the best filter of each law is chosen on the validation launches of the set
it was LEARNED on.  Compared with the filters learned on the test set itself.
Usage: python3 experiments/step_10d_transfer.py [--from B] [--to C] [--part test]   Output: outputs/step3/transfer_<from>_<to>_<part>.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
import slipkf as K, immkf as I, step_10b_learn as L
from step_10c_table import boot
OPP = {"cv": True, "imm": False, "imm+mu": False}


def pick(s, c, f):
    base = root / "outputs" / ("step3_opponents" if f in OPP else "step3") / f"{s}_{c}"; R = [json.loads(p.read_text()) for p in sorted(base.glob(f"{f}_s?.json"))]
    return min(R, key=lambda r: r["train_error"]) if R else None


def errors(f, numbers, D):
    """Error of every launch (mm) at 0.2 / 0.5 / 1.0 s."""
    return 1000 * (I.launch_rms(numbers, D, L.GEO, OPP[f], threads=4) if f in OPP else K.launch_rms(numbers, D, L.GEO, L.FILTERS[f][0], threads=4))


def data(s, c, part): return K.make_data([L.apply_condition(L.CAM, np.load(root / "outputs" / L.SETS[s] / f"launch_{i:04d}.npz"), L.CONDITIONS[c], 1000 + i) for i in L.SPLIT[part]], L.HS3, L.prepare)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--from", dest="src", default="B"); ap.add_argument("--to", default="C"); ap.add_argument("--part", default="test"); a = ap.parse_args(); out = {}; F = [f for f in [*L.FILTERS, *OPP] if pick(a.src, "ideal", f)]
    print(f"Learned on {a.src}, tested on the {a.part} launches of {a.to}: mean error at 0.5 s (0.2 / 1.0 s) in mm; in [ ] the same filter learned on {a.to} itself")
    E = {}; show = lambda x: f"{x[1]:.1f} ({x[0]:.1f} / {x[2]:.1f})"
    for c in L.CONDS:
        D = data(a.to, c, a.part)
        for f in F: q, r = pick(a.src, c, f), pick(a.to, c, f); E[c, f] = errors(f, q["numbers"], D); E[c, f, "own"] = errors(f, r["numbers"], D) if r else np.full_like(E[c, f], np.nan)
    print("  " + "filter".ljust(11) + "".join(c.rjust(32) for c in L.CONDS))
    for f in F: print("  " + f.ljust(11) + "".join(f"{show(np.nanmean(E[c, f], 0))} [{np.nanmean(E[c, f, 'own'][:, 1]) if np.isfinite(E[c, f, 'own']).any() else float('nan'):.1f}]".rjust(32) for c in L.CONDS))
    for c in L.CONDS:
        val = lambda f: np.nanmean(np.array(pick(a.src, c, f)["val_mm"])[:, 1]); best = {law: min((f for f in L.FILTERS if f.startswith(law)), key=val) for law in ("roll", "slip")}; d = E[c, best["slip"]][:, 1] - E[c, best["roll"]][:, 1]; b = boot(d); ok = np.isfinite(d)
        line = f"  {c:21s} {best['slip']} - {best['roll']}: {b[0]:+.1f} mm [{b[1]:+.1f}, {b[2]:+.1f}], better in {(d[ok] < 0).sum()} of {ok.sum()}"
        if "imm+mu" in F: i = min(("imm", "imm+mu"), key=val); g = boot(E[c, best["slip"]][:, 1] - E[c, i][:, 1]); line += f" | against {i}: {g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}]"
        print(line); out[c] = dict(best=best, slip_minus_roll=b, errors_mm={f: E[c, f].tolist() for f in F}, ids=L.SPLIT[a.part])
    (root / "outputs" / "step3" / f"transfer_{a.src}_{a.to}_{a.part}.json").write_text(json.dumps(out))


if __name__ == "__main__": main()
