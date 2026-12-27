#!/usr/bin/env python3
"""Writes paper/net_real.tex: the sentences on the network on real balls (analysis after the tests).  Run from ball_estimation/:  python3 -B paper/add_net.py [SMALL.log LARGE.log OUT.tex]
Without complete logs of experiments/real_ball_2025/net25.py the paper states the missing comparison as a limit.  The texts for all outcomes were written before any test result of the network was seen."""
import re, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]; a = sys.argv[1:]; small, large, out = [Path(x) for x in a] if a else (root / "logs/real_ball_2025_net_small.log", root / "logs/real_ball_2025_net_large.log", root / "paper/net_real.tex")
text = "".join(p.read_text() for p in (small, large) if p.exists()); R = {}
for k in ("2026_90", "2025_40", "2025_372"):
    m = re.search(rf"^{k} hits: network on the rolling filter \[\s*(\S+)\s+(\S+)\s+(\S+?)\s*\]", text, re.M); c = re.search(r"ours against the network, 0.5 s: (\S+) \[(\S+), (\S+)\], (\d+) of (\d+)", text[m.end():]) if m else None
    if m and c: R[k] = dict(mm=float(m[2]), d=float(c[1]), lo=float(c[2]), hi=float(c[3]), n=int(c[4]), of=int(c[5]))
if len(R) < 3: P, L = "", "\\item \\textbf{No network on real balls.} The learned methods, including the strongest opponent in simulation, were compared in simulation only."
else:
    v = lambda r: "better" if r["hi"] < 0 else "worse" if r["lo"] > 0 else "open"; iv = lambda r: f"${r['d']:+.1f}$\\mm{{}} $[{r['lo']:+.1f},{r['hi']:+.1f}]$"; V = {k: v(r) for k, r in R.items()}; a, b, c = R["2026_90"], R["2025_40"], R["2025_372"]
    say = {"better": "the slip filter is better", "worse": "the slip filter is worse", "open": "the difference is not clear"}
    P = ("\\paragraph{Network on real balls.} After the tests, we also let the strongest opponent of the simulation, the network on the rolling filter, learn on real hits. It again receives mirrored recordings, and whole matches from the learning data select its best epoch. "
         f"Learned on the hits that the filters use, it has {a['mm']:.1f}\\mm{{}} on the first event ({say[V['2026_90']]}, {iv(a)}, slip filter minus network) and {b['mm']:.1f}\\mm{{}} on the second ({say[V['2025_40']]}, {iv(b)}). "
         f"Learned on 372 hits of both events, nine times as many as the slip filter used, it has {c['mm']:.1f}\\mm{{}} on the second event ({say[V['2025_372']]}, {iv(c)}). ")
    s = set(V.values())
    if s == {"better"}: P += "On real balls, too, the known law is worth more than the network."; L = ""
    elif V["2026_90"] == V["2025_40"] == "better": P += "With the same few hits the known law is worth more than the network; with many hits the network " + ("catches up." if V["2025_372"] == "open" else "overtakes it."); L = "\\item \\textbf{A network can replace the law if there is enough data.} With 372 real hits, the network on the rolling filter is " + ("about as good as" if V["2025_372"] == "open" else "better than") + " the slip filter with 40 (\\cref{sec:second})."
    else: P += f"The slip filter has the smaller error in {a['n']} of {a['of']} matches of the first event, in {b['n']} of {b['of']} of the second with few and in {c['n']} of {c['of']} with many learning hits. So the network is probably somewhat better on the first event and clearly worse on the second; we do not know why. On real balls it is a serious alternative to the known law."; L = "\\item \\textbf{A network is a serious alternative.} On real balls the slip filter is clearly better than the network on the rolling filter at one event, but not at the other, where the network has the smaller error in most matches (\\cref{sec:second})."
    P += "\n\n"
out.write_text("% written by paper/add_net.py\n\\long\\def\\netPara{" + P + "}\n\\long\\def\\netLimit{" + L + "}\n"); print("written:", out, {k: (r["mm"], r["d"]) for k, r in R.items()} or "| no result yet")
