#!/usr/bin/env python3
"""Writes paper/catch_2.tex: every sentence of the paper that depends on the second, larger catch test.  Run from ball_estimation/:  python3 -B paper/add_catch_2.py [RESULT.json OUT.tex]
Without a result file the paper shows the state before the test (red).  With outputs/catch_mppi_2/result.json (big.py table) the text for "confirmed" or "not confirmed" is written; both texts were written BEFORE the test was run."""
import json, re, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]; src, out = (Path(sys.argv[1]), Path(sys.argv[2])) if len(sys.argv) > 2 else (root / "outputs/catch_mppi_2/result.json", root / "paper/catch_2.tex")
one = lambda x: f"{x:.1f}"; sg = lambda x: f"{x:+.1f}"; two = lambda x: f"{x:+.2f}"; pv = lambda p: "p<0.0001" if p < 1e-4 else f"p={p:.4f}" if p < .001 else f"p={p:.3f}"
design = r"\paragraph{Second test.} The first test was inconclusive, and 49 launches are too few for an advantage of this size. We therefore planned one larger test, whose size we calculated from the scatter of the first. Planner, filters, constants and measure stayed the same; the rules were locked before its launches existed, and it is the last catching test of this work. We simulated 3500 new launches on C. "
cmd = lambda n, t: f"\\newcommand{{\\{n}}}{{{t}}}\n"
if not src.exists():
    T = dict(catchAbstract=r"In simulated catching, its advantage was not statistically confirmed in a first test (43.5 against 34.0\,\% of the balls lifted while rolling, $p=0.08$)\open{; result of the larger test}.", catchSection=design + r"\open{Result of the second test: written by add\_catch\_2.py.}", catchLimit=r"The catching tests are simulations \open{and the result of the second test}.", catchConclusion=r"\open{One sentence on the catching test.}")
else:
    R = json.loads(src.read_text()); P, (Q1, Q2, Q3), M, n = R["primary"], R["secondary"], R["means"], R["count"]; a, b, i = M["slip+mu"], M["roll+mu"], M["imm+mu"]; ok = P["confirmed"]
    table = r"""
\begin{table}[t]
\centering\small
\caption{Second catching test: """ + str(n) + r""" launches on C, three noise draws. Time: until the grasp, 9\,s if there is none.}\label{tab:catch2}
\begin{tabular}{@{}lrrr@{}}
\toprule
Forecast from & Lifted rolling & Lifted at all & Time \\
\midrule
""" + "".join(f"{t} & {one(100 * m['motion'])}\\,\\% & {one(100 * m['lifted'])}\\,\\% & {m['time']:.2f}\\,s \\\\\n" for t, m in ((r"Slip filter $+\mu$", a), (r"IMM $+\mu$", i), (r"Rolling filter $+\mu$", b))) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    say = lambda x, name, unit, f: f"{name} (${f(x['difference'])}${unit} $[{f(x['low'])},{f(x['high'])}]$, {'confirmed' if x['confirmed'] else 'not confirmed'}, ${pv(x['holm'])}$ after Holm)"
    res = f"In {n} of them the planner with perfect knowledge lifts the rolling ball. The slip filter lifts {one(100 * a['motion'])}\\,\\% of these balls while they roll, the rolling filter {one(100 * b['motion'])}\\,\\% (\\cref{{tab:catch2}}): ${sg(P['difference'])}$ points $[{sg(P['low'])},{sg(P['high'])}]$, ${pv(P['p'])}$. "
    sec = "The secondary tests against the rolling filter concern the balls lifted at all " + say(Q1, "", " points", sg).strip() + " and the time until the grasp " + say(Q2, "", "\\,s", two).strip() + "; against the IMM, the difference in balls lifted while rolling is " + f"${sg(Q3['difference'])}$ points $[{sg(Q3['low'])},{sg(Q3['high'])}]$ ({'confirmed' if Q3['confirmed'] else 'not confirmed'}, ${pv(Q3['holm'])}$). "
    if ok: res += r"\textbf{The advantage is confirmed.} "; end = r"The better forecast thus helps this simulated robot, although the planner can still correct a wrong forecast until shortly before the grasp."; L = (root / "logs/catch_2_result.log").read_text(); v = re.search(r"at the grasp (\S+) / (\S+) / (\S+) m/s", L).groups(); f3 = [re.search(rf"^{re.escape(k)}\s.*never closed\s+(\S+) %.*itself (\d+), the floor (\d+)", L, re.M).groups() for k in ("slip filter (ours)", "rolling filter", "IMM")]; assert len({x[2] for x in f3}) == 1; end += f" The balls are slow when they are lifted: with perfect knowledge the median is {v[1]}\\ms{{}}, and 90\\,\\% lie between {v[0]} and {v[2]}\\ms{{}}. The hand never closes in {f3[0][0]}\\,\\% of the runs with the slip filter, {f3[1][0]}\\,\\% with the rolling filter and {f3[2][0]}\\,\\% with the IMM. The arm touches the floor in {f3[0][2]} of the {3 * n} runs of each filter and itself in at most {max(int(x[1]) for x in f3)}."
    else: res += r"\textbf{The advantage is again not confirmed.} "; end = r"With this number of launches an advantage of about 9 points would very probably have been found. If the better forecast helps this robot at all, the benefit is small, possibly because the planner sees the ball until shortly before the grasp and corrects wrong forecasts."
    T = dict(catchAbstract=(f"In simulated catching, an arm lifts {one(100 * a['motion'])}\\,\\% of the catchable balls while they roll instead of {one(100 * b['motion'])}\\,\\%; a smaller first test was inconclusive." if ok else f"In simulated catching, two tests confirmed no benefit ({one(100 * a['motion'])} against {one(100 * b['motion'])}\\,\\% of rolling balls lifted in the larger one)."),
             catchSection=design + res + sec + end + "\n" + table, catchLimit=(r"The benefit for catching is shown in simulation only, with one planner (\cref{sec:catch})." if ok else r"In simulated catching, a benefit was not confirmed in two tests (\cref{sec:catch}). The contribution of this paper is the forecast, not the catch."),
             catchConclusion=(f"In simulation, a robot arm that uses the forecast lifts more balls while they still roll ({one(100 * a['motion'])} against {one(100 * b['motion'])}\\,\\%)." if ok else "A benefit for simulated catching was not confirmed."))
out.write_text("% written by paper/add_catch_2.py\n" + "".join(("\\long\\def\\" + k + "{" + v + "}\n") if k == "catchSection" else cmd(k, v) for k, v in T.items())); print("written:", out, "| state before the test" if not src.exists() else "| result filled in: " + ("CONFIRMED" if ok else "NOT CONFIRMED"))
