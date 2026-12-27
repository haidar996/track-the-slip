"""Honest uncertainty of the forecast (limit 9).
Step 1 (done before, nis_all.py): one factor for all noise numbers, measured on B, so that the filter judges the next picture honestly. Then only 80 to 95 % of the 0.5 s errors were inside the 95 % limit.
Step 2, new. Rule (written before the first run): the limit of the forecast gets its own factor for each horizon (0.2, 0.5, 1.0 s): the smallest one with which 95 % of the errors on B are inside. Version b: two factors for each
horizon, one if the forecast path itself hits a wall or the arm base, one if not (the filter knows this when it makes the forecast). Checked on C and D. The forecast itself does not change at all.
  coverage.py run FILTER COND        coverage.py table [FILTER]"""
import sys, json, math, time; sys.dont_write_bytecode = True
from pathlib import Path
R0 = Path(__file__).resolve().parents[2]; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = [str(R0), str(R0 / "experiments")]
import numpy as np, os; os.chdir(R0)
src = (R0 / "experiments/review_2026-12-25/nis_all.py").read_text(); cut = src.index('\ntable() if A[0] == "table"'); N = {}; sys.argv = ["x", "table"]; exec(compile(src[:cut], "nis_all", "exec"), N); K, I, L, p, d = N["K"], N["I"], N["L"], N["p"], N["d"]
HS, OUT, FILTERS = (0.2, 0.5, 1.0), R0 / "outputs/limits/coverage", ("roll+mu", "slip+mu", "imm+mu"); OUT.mkdir(parents=True, exist_ok=True)
def path_ahead(F, imm):
    """Position, covariance and 'was something hit' after each horizon, without new pictures."""
    zero = np.zeros(2); out = []; hit = False
    if imm: X = F.F.copy()
    else: S, C = F._S.copy(), F._P.copy()
    n = 0
    for h in HS:
        while n < round(h * 100):
            v = (X[2:4] if imm else S[2:4]).copy()
            if imm: I._core.immkf_frame(p(X), d(0.01), p(zero), 0, p(F.th), p(F.ths), p(F.geo)); w = X[2:4]
            else: K._core.slipkf_frame(p(S), p(C), d(0.01), p(zero), 0, p(F.th), p(F.geo), F.slip, 1); w = S[2:4]
            hit |= bool((v * w < 0).any() and np.abs(v - w).max() > 0.02); n += 1
        m, Q = N["mixture"](X) if imm else (S[:2], C[:2, :2]); out.append((m.copy(), Q.copy(), hit))
    return out
def run(s, cond, f, num):
    imm = f.startswith("imm"); rows = []
    for i in N["ids"](s):
        raw = np.load(f"outputs/{L.SETS[s]}/launch_{i:04d}.npz"); r = L.apply_condition(L.CAM, raw, L.CONDITIONS[cond], 1000 + i); T, X, V = raw["t_phys"].astype(float), raw["pos"][:, :2].astype(float), raw["vel"][:, :2].astype(float); tc, ok, xy = r["t_capture"], r["valid"], r["xy"]
        fast = np.hypot(*(np.interp(tc, T, V[:, j]) for j in (0, 1))) > 0.05; F = I.IMMKF(num) if imm else K.SlipKF(num, f.startswith("slip")); first = None
        for k in range(len(tc)):
            F.update(float(tc[k]), xy[k] if ok[k] else None, bool(ok[k]))
            if ok[k] and first is None: first = tc[k]
            if k % 12 or first is None or tc[k] - first < 0.1 or not F._on or not fast[k] or tc[k] + 0.5 > T[-1]: continue
            for j, (m, C, hit) in enumerate(path_ahead(F, imm)):
                if tc[k] + HS[j] > T[-1]: continue
                e = m - np.array([np.interp(tc[k] + HS[j], T, X[:, a]) for a in (0, 1)]); rows.append((i, j, float(hit), e @ np.linalg.solve(C, e), math.hypot(*e), math.sqrt(np.trace(C))))
    return np.array(rows)
if ARG[0] == "run":
    f, cond = ARG[1:]; t = time.time(); q = json.loads((R0 / f"experiments/review_2026-12-25/nis/{f}_{cond}.json").read_text()); num = min((json.load(open(f"outputs/{'step3_opponents' if f.startswith('imm') else 'step3'}/B_{cond}/{f}_s{j}.json")) for j in range(3)), key=lambda r: r["train_error"])["numbers"]
    np.savez(OUT / f"{f}_{cond}.npz", **{s: run(s, cond, f, N["scaled"](num, q["factor"])) for s in "BCD"}); print(f"{f} {cond} done, {time.time() - t:.0f} s", flush=True)
else:
    LIM = 5.991
    for f in ARG[1:] or FILTERS:
        print(f"\n{f}: share of the errors inside the 95 % limit (%), honest = 95\n  camera                 ahead   factors (one | no hit, hit)     before: B  C  D      one factor: B  C  D     two factors: B  C  D    two factors on C: no hit, hit    expected size of the error against the real one on C (RMS): before, after")
        for c in L.CONDS:
            z = np.load(OUT / f"{f}_{c}.npz")
            for j, h in enumerate(HS):
                D = {s: z[s][z[s][:, 1] == j] for s in "BCD"}; q = lambda x: np.quantile(x, .95) / LIM; b = D["B"]; one = q(b[:, 3]); two = np.array([q(b[b[:, 2] == k, 3]) if (b[:, 2] == k).sum() > 30 else one for k in (0, 1)]); ins = lambda x, g: 100 * np.mean(x[:, 3] < LIM * g); g2 = lambda x: two[x[:, 2].astype(int)]; C = D["C"]; rm = math.sqrt(np.mean(C[:, 4] ** 2)); ex = lambda g: math.sqrt(np.mean(C[:, 5] ** 2 * g)) / rm
                print(f"  {c if j == 0 else '':22s} {h:3.1f} s   {one:5.1f} | {two[0]:5.1f} {two[1]:5.1f}              " + "  ".join(f"{ins(D[s], 1):3.0f}" for s in "BCD") + "            " + "  ".join(f"{ins(D[s], one):3.0f}" for s in "BCD") + "             " + "  ".join(f"{ins(D[s], g2(D[s])):3.0f}" for s in "BCD") + "            " + "  ".join(f"{ins(C[C[:, 2] == k], two[k]):3.0f}" for k in (0, 1)) + f"               {ex(1):.2f}  {ex(g2(C)):.2f}")
