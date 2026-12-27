#!/usr/bin/env python3
"""Step 6: what happens when the camera is not as the filter believes?  Learned on B, tested on the C development-test launches; nothing is re-learned.
  height   the camera hangs 0.5 / 1 / 2 % higher than believed: all positions are seen too small by this factor
  tilt     the camera is tilted by 0.1 / 0.25 / 0.5 degrees and nobody knows it (0.5 degrees = 26 mm shift on the floor)
  delay    pictures arrive 5 / 10 / 20 ms later or 10 ms earlier than believed
  rate     30, 20 and 15 pictures per second instead of 60
  noise    extra white detection noise of 5 / 10 mm
Usage: python3 experiments/step_13a_robust.py [--train B] [--cond all_real] [--methods roll+mu,slip+mu,imm+mu,knet,gru,res(roll+mu),res(slip+mu)] [--only height]
Output: outputs/step6/robust_<train>_C_<cond>.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import step_11e_evaluate_all as EV
from step_10c_table import boot
L, R, HEIGHT = EV.L, EV.R, 3.0


def height(r, e): return dict(r, xy=r["xy"] / (1 + e))


def tilt(r, deg, direction):
    """Detections of a camera that is tilted by deg about a horizontal axis, converted to the floor as if it looked straight down."""
    a = np.radians(deg); c, s = np.cos(a), np.sin(a); u = np.array([np.cos(direction), np.sin(direction)]); p = r["xy"]; along = p @ u; side = p @ np.array([-u[1], u[0]])
    z = HEIGHT * c + along * s; al = HEIGHT * (along * c - HEIGHT * s) / z; sd = HEIGHT * side / z; return dict(r, xy=al[:, None] * u + sd[:, None] * np.array([-u[1], u[0]]))


def delay(r, ms): return dict(r, t_phys=r["t_phys"] - ms / 1000)                     # the truth at the believed arrival time is already ms later


def rate(r, n): v = r["valid"].copy(); v[np.arange(len(v)) % n != 0] = False; return dict(r, valid=v)


def noise(r, mm, i): return dict(r, xy=r["xy"] + np.random.default_rng([77, i]).normal(0, mm / 1000, r["xy"].shape))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--train", default="B"); ap.add_argument("--cond", default="all_real"); ap.add_argument("--methods", default="roll+mu,slip+mu,imm+mu,knet,gru,res(roll+mu),res(slip+mu)"); ap.add_argument("--only", default=""); a = ap.parse_args(ARGS); ids = L.SPLIT["test"]
    rec = R.records("C", a.cond, ids); dirs = np.random.default_rng(78).uniform(0, 2 * np.pi, len(ids)); T = {"as believed": rec}
    T.update({f"height {100 * e:+.1f} %": [height(r, e) for r in rec] for e in (.005, .01, .02)}); T.update({f"tilt {d} deg": [tilt(r, d, x) for r, x in zip(rec, dirs)] for d in (.1, .25, .5)}); T.update({f"delay {m:+d} ms": [delay(r, m) for r in rec] for m in (-10, 5, 10, 20)})
    T.update({f"rate {60 // n} per s": [rate(r, n) for r in rec] for n in (2, 3, 4)}); T.update({f"noise + {m} mm": [noise(r, m, i) for r, i in zip(rec, ids)] for m in (5, 10)}); out = {}; M = a.methods.split(","); print(f"Learned on {a.train}, tested on C, {a.cond}: 0.5 s error in mm (mean over launches, seeds averaged)"); head = False
    for name, x in T.items():
        if a.only and not name.startswith((a.only, "as")): continue
        E = {m: np.nanmean(np.array(e), 0) for m, e in EV.evaluate(a.train, a.cond, x, M).items()}
        if not head: print("  " + "".ljust(16) + "".join(m.rjust(14) for m in E) + "   slip+mu - roll+mu [95 %]"); head = True
        ok = np.isfinite(E["slip+mu"][:, 1]); b = boot(E["slip+mu"][:, 1] - E["roll+mu"][:, 1]); print("  " + name.ljust(16) + "".join(f"{np.nanmean(e[:, 1]):.1f}".rjust(14) for e in E.values()) + f"   {b[0]:+.1f} [{b[1]:+.1f}, {b[2]:+.1f}]", flush=True); out[name] = {m: np.round(e, 6).tolist() for m, e in E.items()}
    p = root / "outputs" / "step6"; p.mkdir(exist_ok=True)
    if not a.only: (p / f"robust_{a.train}_C_{a.cond}.json").write_text(json.dumps(dict(ids=ids, errors_mm=out)))


if __name__ == "__main__": main()
