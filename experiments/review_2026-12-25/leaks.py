"""1. Is any final launch the same as a learning or development launch, or in two sets?  2. Does the camera noise in the final recordings have the size that the text says?  3. Limits hit during learning."""
import sys, json, glob, os
import numpy as np
sys.path.insert(0, ".")
from dataset import CONDITIONS, apply_condition
from sensing.camera import Pinhole
O = "outputs/"; dev = {"A": "raw_60hz_h3_f49_sq480_with_arm", "B": "raw_60hz_h3_f49_sq480_with_arm_mismatch", "C": "raw_60hz_c_dev"}; S = {}
for s in "ABCD":
    S[s + " final"] = np.array([np.r_[z["p0"], z["v0"]] for z in map(np.load, sorted(glob.glob(O + f"raw_60hz_{s.lower()}_final/launch_????.npz")))])
    if s in dev: S[s + " dev"] = np.array([np.r_[z["p0"], z["v0"]] for z in map(np.load, sorted(glob.glob(O + dev[s] + "/launch_????.npz")))])
K = list(S); print({k: len(v) for k, v in S.items()})
for i, a in enumerate(K):
    for b in K[i + 1:]:
        d = np.abs(S[a][:, None] - S[b][None]).max(-1).min(); n = int((np.abs(S[a][:, None] - S[b][None]).max(-1).min(1) < 1e-6).sum())
        if n or d < 5e-3: print(f"   {a} / {b}: {n} equal launches, closest pair differs by {d:.2g}")
cam = Pinhole(3.0, 49.0, 480, 480); f = cam.f; print("focal length", round(f, 1), "px")
for c in ("noise", "all_real", "all_plane"):
    R, E, V, G = [], [], [], []
    for i in range(0, 500, 5):
        raw = np.load(O + f"raw_60hz_c_final/launch_{i:04d}.npz"); r = apply_condition(cam, raw, CONDITIONS[c], 3_003_000_000 + i); r0 = apply_condition(cam, raw, CONDITIONS["ideal"], 0); v = r["valid"] & r0["valid"]; e = (r["xy"] - r0["xy"])[v]; x = r0["xy"][v]; rad = np.hypot(*x.T); R.append(rad); E.append(np.c_[(e * x).sum(1) / rad, (e[:, 1] * x[:, 0] - e[:, 0] * x[:, 1]) / rad]); V.append(1 - r["valid"].mean()); G.append(r["was_lost"].mean())
    R, E = np.concatenate(R), 1000 * np.concatenate(E); q = CONDITIONS[c]; near, far = R < 0.3, R > 1.1; z = 2.94
    print(f"   {c:10s} lost {100 * np.mean(V):.1f} %, noise (mm) near the centre: radial {E[near, 0].std():.1f}, sideways {E[near, 1].std():.1f}; more than 1.1 m away: radial {E[far, 0].std():.1f}, sideways {E[far, 1].std():.1f}; expected sideways {1000 * q.jitter_px * z / f:.1f}, radial at {R[far].mean():.2f} m {np.hypot(1000 * q.jitter_px * z / f, 0 if q.xy_method == 'plane' else 1000 * R[far].mean() / z * q.k_depth * z * z):.1f}")
print("limits hit during learning on B (start that is used):")
for c in ("ideal", "noise", "all_real", "all_plane", "dropout_silent_noisy"):
    for d, F in (("step3", ("roll", "roll+mu", "roll+mu+E", "slip", "slip+mu", "slip+mu+E")), ("step3_opponents", ("imm", "imm+mu"))):
        for x in F:
            r = min((json.load(open(O + f"{d}/B_{c}/{x}_s{j}.json")) for j in range(3)), key=lambda r: r["train_error"])
            if r["at_bound"]: print(f"   {c:21s} {x:9s}", {k: round(r["numbers"].get(k, 0), 4) for k in r["at_bound"]})
