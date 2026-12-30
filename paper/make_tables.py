#!/usr/bin/env python3
"""Tables of the paper, written from the stored results (no filter runs here).   Run from ball_estimation/:  python3 -B paper/make_tables.py   ->  paper/tables/*.tex"""
import json
from pathlib import Path
import numpy as np
from make_figures import final, root
OUT = root / "paper" / "tables"; OUT.mkdir(exist_ok=True); CAMS = ("ideal", "noise", "all_real", "all_plane", "dropout_silent_noisy"); cell = lambda v, bold: " & " + ("\\textbf{%.1f}" if bold else "%.1f") % v; LINE = "\\midrule\n"; END = " \\\\\n"; put = lambda n, s: ((OUT / n).write_text("% written by paper/make_tables.py\n" + s), print(f"paper/tables/{n}"))

# ------------------------------------------------ all methods in the simulators, 0.5 s ahead
ROWS = [("Constant velocity", "cv"), ("IMM", "imm"), ("IMM\\,+\\,$\\mu$", "imm+mu"), None, ("Rolling filter", "roll"), ("Rolling\\,+\\,$\\mu$", "roll+mu"), ("Rolling\\,+\\,$\\mu$\\,+\\,$e$", "roll+mu+E"), None, ("Slip filter", "slip"), ("Slip\\,+\\,$\\mu$ (main)", "slip+mu"), ("Slip\\,+\\,$\\mu$\\,+\\,$e$", "slip+mu+E"), None,
        ("GRU, 350 launches", "gru"), ("GRU, 1850 launches", "gru+1500"), ("KalmanNet", "knet"), ("Rolling\\,+\\,$\\mu$\\,+\\,network", "res(roll+mu)"), ("Slip\\,+\\,$\\mu$\\,+\\,network", "res(slip+mu)")]
COLS = [("C", c) for c in CAMS] + [("D", "all_real"), ("B", "all_real"), ("A", "all_real")]; E = {k: final(*k) for k in COLS}; best = {k: min(round(float(np.nanmean(e[r[1]])), 1) for r in ROWS if r) for k, e in E.items()}; s = ""
for r in ROWS: s += LINE if r is None else r[0] + "".join(cell(v, v == best[k]) for k in COLS for v in [round(float(np.nanmean(E[k][r[1]])), 1)]) + END
put("sim.tex", s); print({k: int(np.isfinite(e["slip+mu"]).sum()) for k, e in E.items()})

# ------------------------------------------------ real balls
z = np.load(root / "outputs/real_ball_test/result.npz"); S = root / "experiments/review_2026-12-25/spinmem"; ROWS = [("Rolling filter", "roll"), ("Rolling\\,+\\,$\\mu$", "roll+mu"), ("IMM", "imm"), ("IMM\\,+\\,$\\mu$", "imm+mu"), ("Slip filter", "slip"), ("Slip\\,+\\,$\\mu$ (main)", "slip+mu"), None, ("Rolling\\,+\\,$\\mu$, from B", "roll+mu (simulator B)"), ("Slip\\,+\\,$\\mu$, from B", "slip+mu (simulator B)")]
A = {m[1]: np.r_[np.nanmean(z[f"E|{m[1]}"], 0), np.nanmean(z[f"P|{m[1]}"], 0)] for m in ROWS if m}; low = np.min([np.round(a, 1) for a in A.values()], 0); s = ""
for r in ROWS: s += LINE if r is None else r[0] + "".join(cell(v, round(float(v), 1) == low[j]) for j, v in enumerate(A[r[1]])) + END
put("real.tex", s); print({k: int(np.isfinite(z["P|slip+mu"][:, j]).sum()) for j, k in enumerate(("hit comes later", "between", "after"))}, "0.2/0.5/1.0:", np.isfinite(z["E|slip+mu"]).sum(0))

# ------------------------------------------------ the learned numbers of the slip filter
pick = lambda c: min((json.loads((root / f"outputs/step3/B_{c}/slip+mu_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_error"])["numbers"]; R = json.loads((root / "experiments/real_ball/locked_numbers.json").read_text())["slip+mu"]["numbers"]; R5 = min((json.loads((root / f"outputs/real_ball_2025/learned/none_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_mm"])["numbers"]; N = [pick("ideal"), pick("all_real"), R, R5]
ROWS = [("$\\mu_s$", "friction between ball and floor while sliding", "mu_s", 1, ""), ("$a_0$", "rolling deceleration at the start, $\\ell=\\ln a_0$", "a0", 1, "m/s$^2$"), ("$\\kappa$", "growth of the rolling deceleration with speed", "k", 1, "s/m"), ("$e_0$", "restitution of the walls", "e_wall", 1, ""), ("$e_0$", "restitution of the robot base", "e_arm", 1, ""), ("$\\beta$", "fall of the restitution with speed", "beta", 1, "s/m"),
        ("$\\mu_w$", "friction between ball and wall", "mu_w", 1, ""), ("$\\sigma$", "camera noise that the filter assumes", "sigma", 1000, "mm"), ("$q$", "acceleration noise", "q", 1, "m$^2$/s$^3$"), ("$q_w$", "noise of the spin", "q_w", 1, "m$^2$/s$^3$"), ("$\\sigma_b$", "uncertainty of the velocity after an impact", "sig_b", 1, ""), ("$\\sigma_w$", "uncertainty of the spin after an impact", "sig_w", 1, ""),
        ("$s_m$", "share of sliding at the start", "s_m", 1, ""), ("$s_0$", "its uncertainty", "s0", 1, ""), ("$s_\\ell$", "uncertainty of $\\ell$ at the start", "s_l", 1, ""), ("$q_\\mu$", "random walk of $\\ell$", "q_mu", 1, "1/s")]
f = lambda v: "0" if v == 0 else f"{v:#.2g}" if abs(v) < 10 else f"{v:.0f}"; s = "".join(f"{a} & {b} & {u or '--'} & " + " & ".join("--" if k == "e_arm" and i >= 2 else f(m * n[k]) for i, n in enumerate(N)) + " \\\\\n" for a, b, k, m, u in ROWS); put("numbers.tex", s)

# ------------------------------------------------ path fit and uncertain place of the wall (review 7, analysis after the tests)
EV, CO = json.loads((root / "outputs/review_7/compare_test.json").read_text())["events"], json.loads((root / "outputs/review_7/combine.json").read_text()); Y = ("2026", "2025"); s = ""
one = lambda k: [x for y in Y for x in (EV[y]["b"][k], EV[y]["all"][k][1])]; then = lambda f: [x for y in Y for x in (EV[y]["b"]["path fit"], f(y))]
ROWS = [("Rolling\\,+\\,$\\mu$", one("rolling")), ("\\quad with $\\sigma_p$", one("rolling+place")), ("\\quad then path fit", then(lambda y: EV[y]["both"])), None, ("Slip\\,+\\,$\\mu$ (main)", one("slip")), ("\\quad with $\\sigma_p$", one("slip+place")), ("\\quad then path fit", then(lambda y: CO[y]["slip, then fit - slip"]["a"])),
        ("\\quad with $\\sigma_p$, then path fit", then(lambda y: CO[y]["slip+place, then fit - slip+place"]["a"])), None, ("Constant slip\\,+\\,$\\mu$", one("constant")), ("\\quad with $\\sigma_p$", one("constant+place"))]
low = np.min([np.round(r[1], 1) for r in ROWS if r], 0)
for r in ROWS: s += LINE if r is None else r[0] + "".join(cell(v, round(float(v), 1) == low[j]) for j, v in enumerate(r[1])) + END
put("fit.tex", s)

# ------------------------------------------------ all methods on the real balls (experiments/all_methods_2026-12-29)
A = json.loads((root / "outputs/all_methods/real.json").read_text()); FEW, MANY = "90 / 40", "411 / 372"; s = ""
ROWS = ["No slip", ("Rolling\\,+\\,$\\mu$ $\\dagger$", FEW, "rolling"), "Slip, but the amount is not known", ("IMM\\,+\\,$\\mu$", FEW, "imm"), ("Forgets the spin\\,+\\,$\\mu$", FEW, "forgets"),
        "The amount is known", ("Slip\\,+\\,$\\mu$ (ours) $\\dagger$", FEW, "ours"), ("Constant slip\\,+\\,$\\mu$", FEW, "constant"), ("Rolling\\,+\\,$\\mu$, then path fit", FEW, "rolling, then fit"),
        "Learned from recorded hits", ("Rolling\\,+\\,$\\mu$ with network", FEW, "network on rolling, few"), ("Rolling\\,+\\,$\\mu$ with network", MANY, "network on rolling, many"),
        "Our filter and something more", ("Slip\\,+\\,$\\mu$, then path fit", FEW, "ours, then fit"), ("Extended slip filter $\\dagger$", "113 / 43", "extended"), ("Slip\\,+\\,$\\mu$ with network", FEW, "network on ours, few"), ("Slip\\,+\\,$\\mu$ with network", MANY, "network on ours, many")]
low = {(y, j): min(round(v[j], 1) for v in A[y]["mean"].values() if v[j] is not None) for y in Y for j in range(3)}
for r in ROWS:
    if isinstance(r, str): s += (LINE if s else "") + "\\multicolumn{10}{@{}l}{\\emph{" + r + "}}" + END; continue
    s += "\\quad " + r[0] + " & " + r[1]
    for y in Y: d = A[y]["against_rolling"].get(r[2]); s += "".join(" & --" if v is None else cell(v, round(v, 1) == low[y, j]) for j, v in enumerate(A[y]["mean"][r[2]])) + (" & --" if d is None else f" & ${d['difference']:+.1f}$ $[{d['low']:+.1f},{d['high']:+.1f}]$")
    s += END
put("all.tex", s)
# ------------------------------------------------ tested programs, corrected ones, and constants learned again; the slip fixed at 12 values (experiments/{crossing_time,corrected_programs}_2026-12-30)
C, G = (json.loads((root / f"outputs/{d}/result.json").read_text()) for d in ("crossing_time", "corrected_programs")); s = ""; three = lambda v: "".join(f" & {x:.1f}" for x in v)
for name, k in (("Rolling\\,+\\,$\\mu$", "rolling"), ("IMM\\,+\\,$\\mu$", "imm"), ("Forgets\\,+\\,$\\mu$", "forgets"), ("Constant slip\\,+\\,$\\mu$", "constant"), ("Slip\\,+\\,$\\mu$ (ours)", "ours"), ("Extended slip", "extended")):
    q = G["sim"]["learned_again"]["constant-slip test, C"].get(k); s += name + "".join(three([C[y]["filters"][k][n][1] for n in ("original", "limited")] + [G["real"][y]["means"]["learned again"][k][1]]) for y in Y) + (three(q) if q else " & -- & -- & --") + END
s += LINE
for i, x in enumerate(C["2026"]["sweep"]["original, all"]["slip"]): s += f"Slip fixed at {x:.2f}" + "".join(three([C[y]["sweep"][n + ", all"]["mean"][i] for n in ("original", "limited")] + [G["real"][y]["sweep"]["all"]["mean"][i]]) for y in Y) + " & & &" + END
put("error.tex", s)
