"""Errors per hit of the filter that forgets the spin, RoboCup 2025 (memory25.py printed only the means).  Same core, constants and hits; must give the logged 87.5 mm.  Run from ball_estimation/."""
import sys, json; sys.dont_write_bytecode = True; sys.argv = sys.argv[:1]
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "experiments/review_2026-12-25/spinmem")); import slipkf as K; assert "spinmem" in K.__file__
sys.path[:0] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import numpy as np, real_data as RD
NEW = R / "outputs/real_ball_2025"; J = json.loads((NEW / "result.json").read_text())
class names:
    def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(J["test_matches"]) if (Path(p).parent / f"{k}.npz").exists()]
RD.OFFSET, RD.glob = J["offset_mm"], names(); H = RD.load_hits(NEW); D = RD.build(H, (0.2, 0.5, 1.0))[0]; best = min((json.loads((NEW / f"memory/forgets_s{j}.json").read_text()) for j in range(3)), key=lambda q: q["train_mm"]); e = 1000 * K.launch_rms(best["numbers"], D, RD.GEO, True, threads=1); m = np.nanmean(e, 0); print("forgets 2025, 0.2 / 0.5 / 1.0 s:", m.round(1)); assert round(float(m[1]), 1) == 87.5; np.save(R / "outputs/all_methods/forgets_2025.npy", e)
