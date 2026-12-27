"""Main result a second time from the raw recordings: own scoring code written from the text of the protocol, online filters that get one picture after the other.  Usage: own_score.py PART OF"""
import sys, json, math
from pathlib import Path
import numpy as np
sys.path.insert(0, "."); import slipkf as K, immkf as I
from dataset import CONDITIONS, apply_condition
from sensing.camera import Pinhole
part, of = int(sys.argv[1]), int(sys.argv[2]); J = json.load(open("outputs/step8/final_B_C_all_real.json")); ids = J["ids"][part::of]; cam = Pinhole(3.0, 49.0, 480, 480); worst = {}; out = []
best = lambda folder, f: min((json.load(open(f"outputs/{folder}/B_all_real/{f}_s{j}.json")) for j in range(3)), key=lambda r: r["train_error"])["numbers"]
F = {"roll+mu": lambda: K.SlipKF(best("step3", "roll+mu"), False), "slip+mu": lambda: K.SlipKF(best("step3", "slip+mu"), True), "imm+mu": lambda: I.IMMKF(best("step3_opponents", "imm+mu"))}; F = {k: f() for k, f in F.items()}
for i in ids:
    raw = np.load(f"outputs/raw_60hz_c_final/launch_{i:04d}.npz"); r = apply_condition(cam, raw, CONDITIONS["all_real"], 3_003_000_000 + i)
    tc, seen, xy = r["t_capture"], r["valid"], r["xy"]; T, X, V = raw["t_phys"].astype(float), raw["pos"][:, :2].astype(float), raw["vel"][:, :2].astype(float); at = lambda A, t: np.array([np.interp(t, T, A[:, j]) for j in (0, 1)])
    first = next((k for k in range(len(tc)) if seen[k]), None); row = {}
    for name, f in F.items():
        f.reset(); sq = [[], [], []]
        for k in range(len(tc)):
            f.update(float(tc[k]), xy[k] if seen[k] else None, bool(seen[k]))                       # the filter sees only pictures up to number k
            if k % 6 or first is None or tc[k] - tc[first] < 0.1 or not f._on: continue
            now = tc[k] + 0.04                                                                       # the picture arrives 40 ms late
            if math.hypot(*at(V, now)) < 0.05: continue
            for j, h in enumerate((0.2, 0.5, 1.0)):
                if now + h <= T[-1]: sq[j].append(((np.array(f.forecast(0.04 + h)[:2]) - at(X, now + h)) ** 2).sum())
        row[name] = [1000 * math.sqrt(sum(q) / len(q)) if q else float("nan") for q in sq]
    out.append([i, *(x for n in F for x in row[n])]); p = J["ids"].index(i)
    for n in F: a, b = np.array(row[n]), np.array([np.nan if v is None else v for v in J["errors"][n][0][p]], float); assert (np.isfinite(a) == np.isfinite(b)).all(), (i, n, a, b); worst[n] = max(worst.get(n, 0), np.nanmax(np.abs(a - b)) if np.isfinite(a).any() else 0)
np.save(f"experiments/review_2026-12-25/own_{part}.npy", np.array(out)); print(part, len(ids), "launches; largest difference to the stored errors (mm):", {k: float(f"{v:.2g}") for k, v in worst.items()})
