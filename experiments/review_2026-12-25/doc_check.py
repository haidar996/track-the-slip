"""Every number of sections 1 to 4 of final_test_results_2026-12-25.md again from the stored errors per launch, with simple code of its own."""
import json, math, re, random
import numpy as np
O = "outputs/step8/final_"; txt = open("docs/final_test_results_2026-12-25.md").read(); bad = []
def err(pair, c):
    J = json.load(open(f"{O}{pair}_{c}.json")); A = {m: np.array([[[np.nan if v is None else v for v in l] for l in s] for s in e], float) for m, e in J["errors"].items()}; scored = np.any([np.isfinite(a).any(0) for a in A.values()], 0); return {m: np.where(~np.isfinite(a) & scored, 1000.0, a).mean(0) for m, a in A.items()}
def boot(d): r = np.random.default_rng(5); return np.percentile([d[r.integers(0, len(d), len(d))].mean() for _ in range(4000)], [2.5, 97.5])
E = {p: err(p, "all_real") for p in ("B_C", "B_D", "B_B", "B_A", "A_A")}
rows = {"constant velocity": "cv", "GRU, 350 launches": "gru", "GRU, 1500 launches": "gru+1500", "KalmanNet": "knet", "IMM + mu": "imm+mu", "roll + mu": "roll+mu", "slip + mu": "slip+mu", "network on roll + mu": "res(roll+mu)", "network on slip + mu": "res(slip+mu)", "slip + mu + E": "slip+mu+E"}
n = 0
for l in txt[txt.index("## 3."):txt.index("## 4.")].splitlines():
    c = [x.strip().strip("*") for x in l.split("|")[1:-1]]
    if len(c) == 5 and c[0] in rows:
        for v, p in zip(c[1:], ("B_C", "B_D", "B_B", "B_A")): w = np.nanmean(E[p][rows[c[0]]][:, 1]); n += 1; (abs(float(v.strip('*')) - w) > 0.051) and bad.append((c[0], p, v, round(w, 2)))
print(n, "table values of section 3 checked; wrong:", bad or "none")
T = [("C, ideal camera", "B_C", "ideal", "roll+mu+E"), ("C, noise", "B_C", "noise", "roll+mu"), ("C, all_plane", "B_C", "all_plane", "roll+mu"), ("C, silent dropouts", "B_C", "dropout_silent_noisy", "roll"), ("C, all_real", "B_C", "all_real", "knet"), ("B, all_real", "B_B", "all_real", "roll+mu"), ("D, all_real", "B_D", "all_real", "roll+mu")]
for name, p, c, ref in T:
    e = err(p, c); d = e["slip+mu"][:, 1] - e[ref][:, 1]; d = d[np.isfinite(d)]; lo, hi = boot(d); line = next(l for l in txt.splitlines() if l.startswith(f"| {name} |")); print(f"   {name:20s} mine: {d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}] better {(d < 0).sum()} of {len(d)}   | text: {' | '.join(x.strip() for x in line.split('|')[3:6])}")
s = err("B_C", "dropout_silent_noisy"); print("silent dropouts C: slip+mu", round(np.nanmean(s["slip+mu"][:, 1]), 1), " network on it", round(np.nanmean(s["res(slip+mu)"][:, 1]), 1), " with the test:", {k: round(np.nanmean(v[:, 1]), 1) for k, v in s.items() if "slip+mu" in k and "test" in k})
print("A learned on A: slip+mu", round(np.nanmean(E["A_A"]["slip+mu"][:, 1]), 1), " roll+mu", round(np.nanmean(E["A_A"]["roll+mu"][:, 1]), 1))
print("without adaptive friction on C / D / B (all_real, 0.5 s): slip", [round(np.nanmean(E[p]["slip"][:, 1]), 1) for p in ("B_C", "B_D", "B_B")], " roll", [round(np.nanmean(E[p]["roll"][:, 1]), 1) for p in ("B_C", "B_D", "B_B")])
m = lambda x: np.nanmedian(E["B_C"][x][:, 1]); q = lambda x: np.nanpercentile(E["B_C"][x][:, 1], 90); print("C, all_real: median error roll+mu", round(m("roll+mu"), 1), " slip+mu", round(m("slip+mu"), 1), "; 90 % of the launches below", round(q("roll+mu"), 1), round(q("slip+mu"), 1), "; largest", round(np.nanmax(E["B_C"]["roll+mu"][:, 1])), round(np.nanmax(E["B_C"]["slip+mu"][:, 1])))
