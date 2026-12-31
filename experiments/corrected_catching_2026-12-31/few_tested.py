"""Check B2 for the two networks with few hits on the rolling filter (net25.py small).  networks.py did this check only for the networks of net_fair.py; found on 2026-12-31 at 20:33, after the table of the results had been read.
The unchanged program with the TESTED filters, called in the same way as the corrected run, must give the stored errors of every hit of every seed.   Run from ball_estimation/:  python3 -W ignore -B experiments/corrected_catching_2026-12-31/few_tested.py"""
import sys, time; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import networks as W; import numpy as np
where = W.OUT / "real_tested"; t = time.time(); print(time.strftime("%Y-%m-%d %H:%M:%S"), "few hits, rolling filter, tested programs", flush=True)
W.run_real("net25.py", [('OUT = NEW / "net"; OUT.mkdir(exist_ok=True)', "OUT = _OUT"), ('if A[0] == "small":', '_CORE(K)\nif A[0] == "small":')], where, "tested", ["small"]); far = {}
for n in ("2026_90", "2025_40"):
    a, b = np.load(where / f"{n}.npy"), np.load(W.Y5 / "net" / f"{n}.npy"); assert a.shape == b.shape and (np.isnan(a) == np.isnan(b)).all(), n; far[n] = float(np.nanmax(np.abs(a - b)))
print("CHECK B2, few hits: largest difference to the stored errors of the single hits (mm):", {k: f"{v:.1e}" for k, v in far.items()}, "PASSED" if max(far.values()) < 1e-3 else "FAILED", f"; {time.time() - t:.0f} s")
