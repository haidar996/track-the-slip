#!/usr/bin/env python3
"""Writes paper/net_real.tex: table and sentences on networks and the extended filter on real balls (analysis after the tests).  Run from ball_estimation/:  python3 -B paper/add_net.py
Sources: stored errors per hit of experiments/real_ball_2025/net25.py small (few hits, rolling filter) and net_fair.py (many hits; network on the slip filter), logs/real_ball_net_fair_*.log.
Version of 2026-12-27.  The old text said "clearly worse at the second event"; that came from net25.py large, where the network corrected a filter of the wrong event (docs/committee_review_4_2026-12-27.md).
Many hits: the variant (pooled or tuned) with the smaller mean validation error, for both filters."""
import re, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; NEW = root / "outputs/real_ball_2025"; sys.path[:0] = [str(root / "experiments/real_ball"), str(root / "experiments"), str(root)]; import real_test as T
z5 = np.load(NEW / "result.npz", allow_pickle=True); u = z5["kind"] == 0; z6 = np.load(root / "outputs/real_ball_test/result.npz"); load = lambda p: np.load(NEW / p); LOG = {y + s: (root / f"logs/real_ball_net_fair_{y}{t}.log").read_text() for y in ("2026", "2025") for s, t in (("", ""), ("s", "_slip"))}


def val(log, k):
    """Mean validation error (mm) of the three seeds."""
    v = [float(x) for x in re.findall(rf"^   {k} seed \d: .*?-> (\S+) mm", log, re.M)]; assert len(v) == 3, k; return np.mean(v)


def many(y, s): k = min(("pooled", "tuned"), key=lambda k: val(LOG[y + s], k)); return k, load(f"net_fair/{y}_{k}{'_slip' if s else ''}.npy")


E = {}; WHICH = {}
for y, m, roll, slip, few in (("2026", z6["match"], z6["E|roll+mu"], z6["E|slip+mu"], "2026_90"), ("2025", z5["match"][u], z5["E|rolling"][u], z5["E|ours"][u], "2025_40")):
    (kr, r), (ks, s) = many(y, ""), many(y, "s"); WHICH[y] = (kr, ks); E[y] = dict(match=m, roll=roll, slip=slip, roll_few=load(f"net/{few}.npy"), roll_many=r.mean(0), slip_few=load(f"net_fair/{y}_own_slip.npy").mean(0), slip_many=s.mean(0), other=load(f"net_fair/{y}_other.npy").mean(0), seeds=[float(x) for x in re.search(r"2025_40 hits: .*?seeds at 0.5 s \[(.*?)\]", (root / "logs/real_ball_2025_net_small.log").read_text()).group(1).split(",")])
    n = {k: len(v) for k, v in E[y].items() if k != "seeds"}; assert len(set(n.values())) == 1, n
mean = lambda y, k, j=1: float(np.nanmean(E[y][k][:, j]))
def cmp(y, a, b, j=1): r = T.compare(E[y][a][:, j], E[y][b][:, j], E[y]["match"]); return r
iv = lambda r: f"${r['difference']:+.1f}$\\mm{{}} $[{r['low']:+.1f},{r['high']:+.1f}]$"; word = lambda r: "better" if r["high"] < 0 else "worse" if r["low"] > 0 else "open"
X6 = np.load(root / "outputs/review_extended_2026/result.npz"); assert list(X6["match"]) == list(E["2026"]["match"]); E["2026"]["extended"], E["2025"]["extended"] = X6["extended"], z5["E|extended"][u]          # extended filter; 2026: experiments/review_2026-12-26/extended_first_event.py
ROWS = (("Rolling $+\\,\\mu$", "roll", "90 / 40"), ("\\quad with network", "roll_few", "90 / 40"), ("\\quad with network", "roll_many", "411 / 372"), ("Slip $+\\,\\mu$ (main)", "slip", "90 / 40"), ("\\quad with network", "slip_few", "90 / 40"), ("\\quad with network", "slip_many", "411 / 372"), ("\\quad extended", "extended", "113 / 43"))
best = {(y, j): min(round(mean(y, k, j), 1) for _, k, _ in ROWS) for y in E for j in range(3)}; cell = lambda y, k, j: (lambda v: f"\\textbf{{{v:.1f}}}" if v == best[y, j] else f"{v:.1f}")(round(mean(y, k, j), 1))
TAB = ("\\begin{table}[t]\n\\centering\\small\n\\caption{Networks on real balls (analysis after the tests): mean error in mm, 0.2, 0.5 and 1.0\\,s ahead, on the test hits of both events. Hits: number of learning hits (2026 / 2025); above 300, they include all useful hits of the other event. For these networks we tried two ways to learn (all hits together, or the event of the test last); the table shows the better one. Networks: mean of three seeds. Bold: smallest error.}\\label{tab:net}\n\\footnotesize\\setlength{\\tabcolsep}{2.6pt}\n\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n & & \\multicolumn{3}{c}{2026} & \\multicolumn{3}{c}{2025} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\nMethod & Hits & 0.2\\,s & 0.5\\,s & 1.0\\,s & 0.2\\,s & 0.5\\,s & 1.0\\,s \\\\\n\\midrule\n"
       + "".join(("\\midrule\n" if k == "slip" else "") + f"{n} & {h} & " + " & ".join(cell(y, k, j) for y in ("2026", "2025") for j in range(3)) + " \\\\\n" for n, k, h in ROWS) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
A = {(y, a, b, j): cmp(y, a, b, j) for y in E for a, b in (("slip", "roll_few"), ("slip", "roll_many"), ("slip", "other"), ("slip_few", "roll_few"), ("slip_many", "roll_many"), ("slip_few", "slip"), ("slip_many", "slip"), ("extended", "slip"), ("extended", "roll_few"), ("extended", "roll_many"), ("extended", "slip_many")) for j in range(3)}


def text():
    """The content of net_real.tex.  Every statement in words is tied to the numbers by an assertion."""
    a, w = (lambda y, x, z, j=1: A[y, x, z, j]), (lambda y, x, z, j=1: word(A[y, x, z, j])); one = lambda v: f"{abs(v):.1f}"
    for y in E:                                                                                       # the variant with the smaller validation error is also the better one on the test hits, for both filters
        for t, k in zip(("", "_slip"), WHICH[y]): m = {v: float(np.nanmean(load(f"net_fair/{y}_{v}{t}.npy").mean(0)[:, 1])) for v in ("pooled", "tuned")}; assert min(m, key=m.get) == k, (y, t, m)
        assert min(mean(y, k) for _, k, _ in ROWS) == mean(y, "slip_many")                            # the network on the slip filter has the smallest error 0.5 s ahead
    assert w("2026", "slip", "roll_few") == "open" and w("2025", "slip", "roll_few") == "better" and w("2026", "slip", "roll_many") == "worse" and w("2025", "slip", "roll_many") == "open" and w("2025", "slip", "roll_many", 2) == "better"
    assert all(w(y, "slip", "other") == "better" and w(y, "slip_many", "roll_many") == "better" and w(y, "slip_many", "slip") == "better" for y in E) and w("2026", "slip_few", "roll_few") == "open" and w("2025", "slip_few", "roll_few") == "better"
    sd = E["2025"]["seeds"]; d = lambda y, x, z: one(a(y, x, z)["difference"]); ci = lambda y, x, z: (lambda r: f"$[{r['low']:+.1f},{r['high']:+.1f}]$")(a(y, x, z))
    D = lambda y, x, z, j=1: iv(a(y, x, z, j)); ex = a("2026", "extended", "slip"); assert w("2026", "extended", "slip") == "better" and w("2025", "extended", "roll_many") == "open" and w("2025", "extended", "slip_many") == "open"
    para = ("After the tests, we let the strongest opponent of the simulation, the network on the rolling filter, learn on real hits, and we put the same network on the slip filter (\\cref{tab:net}). "
            "As before, the networks also receive mirrored recordings; whole matches of the learning data serve to choose the best epoch. The networks learn either from the few hits that the filters use, or also from all useful hits of the other event.\n\n"
            f"With few hits, the network on the rolling filter is not clearly different from the slip filter at the first event (slip filter minus network: {D('2026', 'slip', 'roll_few')}) and worse at the second ({D('2025', 'slip', 'roll_few')}). There its three learning runs on 40 hits scatter from {min(sd):.1f} to {max(sd):.1f}\\mm{{}}. "
            f"With several hundred hits it is better than the slip filter at the first event ({D('2026', 'slip', 'roll_many')}) and not clearly different at the second ({D('2025', 'slip', 'roll_many')}). There the slip filter is better 1.0\\,s ahead ({D('2025', 'slip', 'roll_many', 2)}). "
            f"Networks that learned only from the other event are worse than the slip filter, by {d('2026', 'slip', 'other')} and {d('2025', 'slip', 'other')}\\mm{{}}, although the rolling filter below them has the constants of the tested event.\n\n" + TAB + "\n"
            "\\paragraph{The law below a network.} At both events, the network on the slip filter has the smallest error 0.5\\,s ahead. "
            f"With many hits, the difference to the network on the rolling filter is {D('2026', 'slip_many', 'roll_many')} at the first and {D('2025', 'slip_many', 'roll_many')} at the second event, with few hits {D('2026', 'slip_few', 'roll_few')} and {D('2025', 'slip_few', 'roll_few')}. The law thus still helps a network, most of all when data are scarce. "
            f"The network also corrects the slip filter, by {d('2026', 'slip_many', 'slip')} and {d('2025', 'slip_many', 'slip')}\\mm{{}}, so our law does not describe everything. The additions of the extended filter explain a part of this: we ran it on the test hits of the first event after all tests, and its error was {ex['a']:.1f}\\mm{{}} ({iv(ex)} against the slip filter). We do not know the rest.\n\n")
    limit = "\\item \\textbf{With enough data a network is as good or better.} After learning from several hundred real hits, the network on the rolling filter is not clearly different from the slip filter at one event and better at the other (\\cref{tab:net}). A network also improves the slip filter itself, mainly at the first event, and the extended filter closes only a part of this gap."
    return "% written by paper/add_net.py\n\\long\\def\\netPara{" + para + "}\n\\long\\def\\netLimit{" + limit + "}\n"


if __name__ == "__main__":
    if sys.argv[1:] == ["show"]:
        for (y, a, b, j), r in A.items(): print(f"{y} {a:9s} minus {b:9s} {(0.2, 0.5, 1.0)[j]} s: {r['a']:6.1f} {r['b']:6.1f}  {r['difference']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}] {word(r):6s} {r['matches_better']}/{r['matches']}")
    print("variants with many hits (rolling, slip):", WHICH); (root / "paper/net_real.tex").write_text(text()); print("written: paper/net_real.tex")
