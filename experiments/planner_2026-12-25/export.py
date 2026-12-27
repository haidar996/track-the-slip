"""Launches of simulator C as plain files for the new planner, because it runs in its own Python environment.   python3 -B export.py DATA FOLDER [LIST.json]
DATA = dev or final (final only with unchanged locked files); LIST.json = only these launches.  One file per launch: true motion of the ball, physics of the launch, and the camera pictures (condition all_real) as the estimators get them,
for the three noise draws of the locked catch test (same function, same seeds).  Files that exist are kept."""
import sys, json; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from remote import locked


def main(data, folder, ids=None, draws=3):
    CT = locked(); CT.NAME = data; out = Path(folder); out.mkdir(parents=True, exist_ok=True); assert data in ("dev", "final")
    if data == "final": from step_15a_make_final import guard, complete; guard(); every = complete("final", "C"); assert ids is None and len(every) == 500
    else: every = sorted(int(p.stem[-4:]) for p in (CT.root / "outputs" / "raw_60hz_c_dev").glob("launch_????.npz"))
    ids = every if ids is None else ids
    for i in ids:
        f = out / f"launch_{i:04d}.npz"
        if f.exists(): continue
        R = [CT.launch(i, "all_real", d) for d in range(draws)]; raw = R[0][0]; g = out / f"part_{i:04d}.npz"
        np.savez(g, t=raw["t_phys"], pos=raw["pos3"], vel=raw["vel3"], spin=raw["spin"], a0=raw["phys_a0"], k=raw["phys_k"], mu_s=raw["phys_mu_s"], **{f"{q}_{d}": rec[q] for d, (_, rec) in enumerate(R) for q in ("t_capture", "t_arrival", "xy", "valid")}); g.rename(f)
    (out / "ids.json").write_text(json.dumps([int(i) for i in ids])); print(len(ids), "launches of the set", data, "in", out)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else None)
