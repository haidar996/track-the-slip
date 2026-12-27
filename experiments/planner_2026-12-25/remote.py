"""The LOCKED estimators of the project for the new planner.  The planner has its own Python environment without torch and without our modules, so a helper process runs the estimators in the project's environment (step_14a_catch.estimator, learned on B)
and answers through pipes.  No filter is copied, and the helper never gets the true motion of the ball.
  in the planner:     est = Remote("slip+mu", "all_real", launch, draw); est.update(t, xy, valid); est.ready, est.t; est.forecast(dt)
  python3 -B remote.py test [DATA]     check in the project's environment: forecasts through the pipe = forecasts of the locked estimator asked directly (recorded pictures of 3 launches, 5 methods; no arm, no error is printed)
  python3 -B remote.py serve METHOD COND     the helper itself (started by Remote)
Networks have three learned versions: draw k of the camera noise uses version k (as in the locked catch test).
Messages (doubles): b"n" + launch, draw -> 1;  b"u" + t, x, y, valid -> t, ready;  b"f" + dt -> x, y, vx, vy."""
import os, sys, struct, subprocess; sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent; SIZE = {b"n": (2, 1), b"u": (4, 2), b"f": (1, 4)}


class Remote:
    helper = {}
    def __init__(s, method, cond, i, draw=0):
        k = (method, cond)
        if k not in Remote.helper: Remote.helper[k] = subprocess.Popen([os.environ.get("PROJECT_PYTHON", "/usr/bin/python3"), "-B", str(HERE / "remote.py"), "serve", method, cond], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd="/")
        s.p = Remote.helper[k]; s.t, s.ready = None, False; assert s.ask(b"n", i, draw) == (1.0,)
    def ask(s, k, *x):
        s.p.stdin.write(k + struct.pack(f"<{SIZE[k][0]}d", *x)); s.p.stdin.flush(); n = 8 * SIZE[k][1]; a = s.p.stdout.read(n)
        if len(a) < n: raise RuntimeError(f"the helper with the estimator stopped (code {s.p.poll()})")
        return struct.unpack(f"<{SIZE[k][1]}d", a)
    def update(s, t, xy, valid): t, r = s.ask(b"u", t, *(xy if valid else (0.0, 0.0)), float(bool(valid))); s.t, s.ready = None if t != t else t, r > 0
    def forecast(s, dt): return s.ask(b"f", dt)


def locked():
    """The module of the locked catch test (imported without its command line)."""
    R = HERE.parents[1]; old, sys.argv = sys.argv, sys.argv[:1]; sys.path[:0] = [str(R / "experiments"), str(R), str(R.parent)]; import step_14a_catch as CT; sys.argv = old; return CT


def make(CT, method, cond, i, draw): return CT.estimator(f"{method}#{draw}" if method.startswith(("knet", "gru", "res")) else method, "B", cond, None, i)


def serve(method, cond):
    out = os.fdopen(os.dup(1), "wb"); os.dup2(2, 1); CT = locked(); read = sys.stdin.buffer.read; est = None                     # whatever a module prints goes to the error channel, not into the pipe
    while (k := read(1)):
        x = struct.unpack(f"<{SIZE[k][0]}d", read(8 * SIZE[k][0]))
        if k == b"n": est = make(CT, method, cond, int(x[0]), int(x[1])); a = (1.0,)
        elif k == b"u": est.update(x[0], (x[1], x[2]) if x[3] else None, bool(x[3])); a = (float("nan") if est.t is None else float(est.t), float(bool(est.ready)))
        else: a = tuple(float(v) for v in est.forecast(x[0]))
        out.write(struct.pack(f"<{SIZE[k][1]}d", *a)); out.flush()


def test():
    import numpy as np, time
    CT = locked(); bad = 0; assert CT.NAME == "dev"
    for method in ("roll+mu", "slip+mu", "imm+mu", "knet", "cv"):
        n, e, w = 0, 0.0, []
        for j, i in enumerate(sorted(int(p.stem[-4:]) for p in (CT.root / "outputs" / "raw_60hz_c_dev").glob("launch_????.npz"))[5:200:70]):
            rec = CT.launch(i, "all_real", j)[1]; a, b = make(CT, method, "all_real", i, j), Remote(method, "all_real", i, j)
            for t, xy, ok in zip(rec["t_capture"][:150], rec["xy"], rec["valid"]):
                a.update(float(t), tuple(xy) if ok else None, bool(ok)); b.update(float(t), tuple(xy) if ok else None, bool(ok)); bad += bool(a.ready) != b.ready
                if a.ready:
                    bad += abs(a.t - b.t) > 0
                    for dt in (0.0, 0.3, 1.0): w0 = time.perf_counter(); y = b.forecast(dt); w.append(time.perf_counter() - w0); e = max(e, float(np.abs(np.array(a.forecast(dt)) - y).max())); n += 1
        bad += e > 0 or n < 500; print(f"{'ok ' if e == 0 and n >= 500 else 'BAD'} {method:8s} {n} forecasts, largest difference {e:.1e}, {1e3 * np.median(w):.2f} ms per question", flush=True)
    print("ALL OK" if not bad else f"{bad} BAD"); return bad


if __name__ == "__main__": serve(*sys.argv[2:4]) if sys.argv[1] == "serve" else sys.exit(test() > 0)
