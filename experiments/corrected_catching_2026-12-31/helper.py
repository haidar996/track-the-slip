"""Helper process with the filter for the planner, same messages as experiments/planner_2026-12-25/remote.py (serve).  Rules: docs/corrected_catching_design.md.
The CORRECTED filter answers.  The TESTED filter gets the same pictures and the same questions, silently, and its answers are only compared.
For every run one line goes to the file DIFF_LOG: launch, draw, number of questions, number of answers with any difference, time of the picture at the first difference, largest difference of the position (mm).
No locked file is changed: the corrected programs are compiled copies (experiments/crossing_time_2026-12-30/crossing_time.py, function limited)."""
import os, sys; sys.dont_write_bytecode = True; out = os.fdopen(os.dup(1), "wb"); os.dup2(2, 1)          # as in remote.py: whatever a module prints goes to the error channel, not into the pipe
import json, math, struct
from pathlib import Path
METHOD, COND = sys.argv[-2:]; ROOT = Path(__file__).resolve().parents[2]; assert METHOD in ("slip+mu", "roll+mu", "imm+mu") and "serve" in sys.argv
sys.argv = sys.argv[:1]; sys.path.insert(0, str(ROOT / "experiments/planner_2026-12-25")); import remote; CT = remote.locked()
sys.path.insert(0, str(ROOT / "experiments/crossing_time_2026-12-30")); sys.argv = [sys.argv[0], "none"]; import crossing_time as X
K, I = CT.K, CT.I; TESTED, CORRECTED = (K._core, I._core), (X.limited(K, "imm"), X.limited(I, "imm")); assert all(a._name != b._name for a, b in zip(TESTED, CORRECTED))


def use(core): K._core, I._core = core


class Pair:
    def __init__(s, launch, draw): s.run = dict(method=METHOD, launch=launch, draw=draw, asked=0, different=0, first=None, largest_mm=0.0); use(CORRECTED); s.a = remote.make(CT, METHOD, COND, launch, draw); use(TESTED); s.b = remote.make(CT, METHOD, COND, launch, draw)
    def update(s, t, xy, valid):
        use(CORRECTED); s.a.update(t, xy, valid); use(TESTED); s.b.update(t, xy, valid); assert (s.a.t, bool(s.a.ready)) == (s.b.t, bool(s.b.ready)); return float("nan") if s.a.t is None else float(s.a.t), float(bool(s.a.ready))
    def forecast(s, dt):
        use(CORRECTED); a = tuple(float(v) for v in s.a.forecast(dt)); use(TESTED); b = tuple(float(v) for v in s.b.forecast(dt)); r = s.run; r["asked"] += 1
        if a != b: r["different"] += 1; r["first"] = s.a.t if r["first"] is None else r["first"]; r["largest_mm"] = max(r["largest_mm"], 1000 * math.hypot(a[0] - b[0], a[1] - b[1]))
        return a
    def close(s):
        with open(os.environ["DIFF_LOG"], "a") as f: f.write(json.dumps(s.run) + "\n")


if __name__ == "__main__":
    read, SIZE, est = sys.stdin.buffer.read, remote.SIZE, None
    while (k := read(1)):
        x = struct.unpack(f"<{SIZE[k][0]}d", read(8 * SIZE[k][0]))
        if k == b"n": est and est.close(); est = Pair(int(x[0]), int(x[1])); a = (1.0,)
        elif k == b"u": a = est.update(x[0], (x[1], x[2]) if x[3] else None, bool(x[3]))
        else: a = est.forecast(x[0])
        out.write(struct.pack(f"<{SIZE[k][1]}d", *a)); out.flush()
    est and est.close()
