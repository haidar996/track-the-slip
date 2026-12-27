"""Physics switch for the ekf-mu mismatch evaluation (audit A1; design docs/A1_ekfmu_mismatch_eval_design.md, 2026-11-10).

Environment variable PHYSICS = matched (default) | mismatch, read by step_0i, step_0k, step_1c, step_1d, step_1e.
  matched : the original data (outputs/raw_60hz_h3_f49_sq480_with_arm) and the original output names, so every existing
            result reproduces bit for bit.
  mismatch: data outputs/raw_60hz_h3_f49_sq480_with_arm_mismatch (same p0, v0, sensor seeds, split); every file these
            scripts WRITE gets the suffix _mismatch, so matched outputs are never touched.
  sim_c   : simulator C (MuJoCo contact, plan Rev 5; added 2026-12-23), data outputs/raw_60hz_c_dev, suffix _sim_c.  Used only by
            step_2a (KalmanNet) and step_8b (GRU); it counts as "not matched", so everything is learned on its own launches.
"""
import os
from pathlib import Path

PHYSICS = os.environ.get("PHYSICS", "matched")
assert PHYSICS in ("matched", "mismatch", "sim_c"), f"PHYSICS must be 'matched', 'mismatch' or 'sim_c', got {PHYSICS!r}"
MISMATCH = PHYSICS != "matched"
SUFFIX = {"matched": "", "mismatch": "_mismatch", "sim_c": "_sim_c"}[PHYSICS]
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
RAW = OUT / ("raw_60hz_c_dev" if PHYSICS == "sim_c" else f"raw_60hz_h3_f49_sq480_with_arm{SUFFIX}")


def out_path(name, suffix=None):
    """outputs/<stem><suffix>.<ext>; 'ekf_mu_eval_errors.pkl.gz' -> 'ekf_mu_eval_errors_mismatch.pkl.gz'."""
    stem, ext = name.split(".", 1)
    return OUT / f"{stem}{SUFFIX if suffix is None else suffix}.{ext}"
