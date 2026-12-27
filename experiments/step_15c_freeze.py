#!/usr/bin/env python3
"""Step 8: checksums (SHA-256) of all code, learned numbers and network weights that the final test uses.  outputs/ is not in git, so this list in git is the proof
that nothing changed after the freeze.  step_15d_opened_files.py checks that the list is complete (it compares it with the files that a rehearsal really opens).
  python3 experiments/step_15c_freeze.py write     docs/protocol_v2_files.txt, docs/protocol_v2_versions.json
  python3 experiments/step_15c_freeze.py verify    every file must still have its checksum, no learned file may be new (the scripts choose the best start of a
                                                   filter among all files), and the packages must have the same version"""
import hashlib, json, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]; LIST, VERSIONS = root / "docs" / "protocol_v2_files.txt", root / "docs" / "protocol_v2_versions.json"
CODE = ["slipkf.py", "slipkf_core.cpp", "immkf.py", "immkf_core.cpp", "sim_c.py", "arena_sim.py", "launches.py", "dataset.py", "physics_cfg.py", "split_500.json", "camera_settings_locked.yaml", "scenes/*.xml", "sensing/*.py", "estimators/*.py",
        *(f"experiments/{n}.py" for n in ("step_1e_eval_ekf_mu", "step_5a_render_final_test", "step_8b_gru_forecaster", "step_9b_make_truth", "step_9c_render_truth", "step_9d_make_truth_pooltool", "step_9f_make_d_records", "step_10b_learn", "step_10c_table", "step_10d_transfer",
                                        "step_11e_evaluate_all", "step_11f_residual", "step_11a_learn_opponents", "knet_cpp", "step_13c_repeat_test", "step_14a_catch", "step_14b_catch_table", "catch_world", "step_15a_make_final", "step_15b_final_test", "step_15c_freeze")), "experiments/knet_core.cpp", "outputs/build/*.so",
        "../shared/*.py", "../../xml and meshes/*.*", "../../xml and meshes/assets/*", "../../xml and meshes/meshes/**/*.*"]                 # the arm of the catch test (teammate's files)
LEARNED = ["outputs/d_shift_fit.json", "outputs/ekf_mu_grid_val.json", "outputs/ekf_mu_learned_h05.json", "outputs/ekf_mu_learned_nll.json", "outputs/ekf_tuning_val.json",
           "outputs/step3/[ABC]_*/*_s?.json", "outputs/step3_opponents/[ABC]_*/*_s?.json", "outputs/step4_residual/[ABC]_*mu_s?.pt", "outputs/gru_*_s?.pt", "outputs/knet_*.pt", "outputs/knet_train*.json", "outputs/knet_long/[ABC]_*_s?.pt", "outputs/knet_long/[ABC]_*_s?.json", "outputs/step6_repeat/noise.json", "outputs/step6_repeat/relearn_*.json", "outputs/step6_repeat/residual/B_dropout_silent_noisy_*_s?.pt"]


def files():
    out = []
    for g in CODE + LEARNED:
        F = sorted(p for p in root.glob(g) if p.is_file()); assert F or g.startswith("outputs/step6_repeat"), f"no file for {g}"; out += F
    return out


digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def versions():
    import importlib, platform, subprocess
    run = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip(); pool = Path.home() / ".venvs/pooltool/bin/python"
    return dict(python=platform.python_version(), **{m: importlib.import_module(m).__version__ for m in ("numpy", "scipy", "mujoco", "torch", "cv2", "pinocchio")}, compiler=run("g++", "-dumpfullversion"), graphics=run("dpkg-query", "-W", "-f=${Package} ${Version} ", "libgl1-mesa-dri", "libglx-mesa0"),
                pooltool=run(str(pool), "-c", "import importlib.metadata as M; print(M.version('pooltool-billiards'), 'numpy', M.version('numpy'))"))


def verify(packages=True):
    """Files of the list that are changed or missing, new learned files, packages with another version."""
    old = dict(reversed(l.split("  ", 1)) for l in LIST.read_text().splitlines()); bad = [n for n, h in old.items() if not (root / n).exists() or digest(root / n) != h]; now = versions() if packages else {}; was = json.loads(VERSIONS.read_text())
    return bad + [f"new: {n}" for n in sorted({str(p.relative_to(root)) for g in LEARNED for p in root.glob(g)} - set(old))] + [f"{k} {was.get(k)} -> {v}" for k, v in now.items() if was.get(k) != v]


if __name__ == "__main__":
    if sys.argv[1] == "write": F = files(); LIST.write_text("".join(f"{digest(p)}  {p.relative_to(root)}\n" for p in F)); VERSIONS.write_text(json.dumps(versions(), indent=1)); print(f"{len(F)} files -> {LIST}\npackages: {versions()}")
    else: B = verify(); print(f"{len(LIST.read_text().splitlines())} files checked, changed or missing: {B if B else 'none'}"); sys.exit(bool(B))
