#!/usr/bin/env python3
"""Compares the numbers in the text of main.tex with the stored results.

text(piece, values...)   the piece of text, with the values computed here in the places <>, must stand in main.tex exactly like that (<mm> = \\mm{})
true(what, condition)    any other check; `has` tests that a piece stands in the text

Final tests: result files.  Development results: tables of the result documents in docs/, row by row (they were compared with the logs before).
Run from ball_estimation/:  python3 -W ignore -B paper/check_numbers.py"""
import json, math, re, sys
import numpy as np
from make_figures import final, hits, root

flat = lambda s: re.sub(r"\s+", " ", s)
TEX = flat("\n".join(l for l in (root / "paper/main.tex").read_text().splitlines() if not l.lstrip().startswith("%"))); BAD, N = [], [0]
import os; from pathlib import Path; C2 = Path(os.environ.get("CATCH2_TEX", root / "paper/catch_2.tex")); MAC = C2.read_text(); BEFORE = "open{" in MAC          # sentences on the second catch test (add_catch_2.py), put where they are printed
NT = Path(os.environ.get("NET_TEX", root / "paper/net_real.tex")).read_text()                                                      # sentences on the network on real balls (add_net.py)
for _n in ("netPara", "netLimit"): TEX = TEX.replace("\\" + _n, flat(re.search(r"def\\" + _n + r"\{(.*?)\}\n(?=\\long|$)", NT, re.S).group(1)))
for _n in ("catchAbstract", "catchSection", "catchLimit", "catchConclusion"):
    _m = re.search(r"(?:newcommand\{\\" + _n + r"\}|def\\" + _n + r")\{(.*?)\}\n(?=\\newcommand|\\long|$)", MAC, re.S); TEX = TEX.replace("\\" + _n, flat(_m.group(1)))
RAW5 = TEX; TEX = re.sub(r"\\textbf\{(\d+\.\d)\}", r"\1", TEX)          # bold numbers in Table 5: compared without the bold, the bold itself is checked below
has = lambda s: flat(s.replace("<mm>", r"\mm{}")) in TEX


def true(what, ok):
    N[0] += 1
    if not ok: BAD.append(what); print("WRONG:", what)


def text(piece, *values):
    for v in values: piece = piece.replace("<>", str(v), 1)
    true("not in the text: " + flat(piece), "<>" not in piece and has(piece))


one = lambda x: f"{x:.1f}"; sign = lambda x: f"{x:+.1f}"; whole = lambda x: f"{x:.0f}"; two = lambda x: f"{x:.2f}"; interval = lambda a, b: f"$[{sign(a)},{sign(b)}]$"; less = lambda a, b: whole(100 * (a - b) / a)
load = lambda p: json.loads((root / p).read_text()); doc = lambda p: (root / "docs" / p).read_text()


def row(d, start, hit=0):
    """Numbers in a table row of a result document, one list per cell.  start = first words of the row, without bold marks."""
    L = [re.sub(r"[*`]", "", l) for l in doc(d).splitlines()]; r = [l for l in L if re.sub(r"\s*\|\s*", "|", l).startswith("|" + start)][hit]
    return [[float(x.replace("−", "-")) for x in re.findall(r"[-−+]?\d+\.?\d*", c)] for c in r.strip().strip("|").split("|")]


# ------------------------------------------------------------------------------------------------ final test in simulation
S = load("outputs/step8/final_stats.json"); P, s2 = S["primary"], S["secondary"]; C = final("C", "all_real"); e = {k: float(np.nanmean(v)) for k, v in C.items()}
text(r"the error 0.5\,s ahead falls from <> to <><mm> compared with the same filter without spin", one(e["roll+mu"]), one(e["slip+mu"]))
text(r"the slip filter has an error of <><mm>, the rolling filter <><mm>. The difference is $<>$<mm> with a 95\,\% interval of <>, a reduction by <>\,\%", one(e["slip+mu"]), one(e["roll+mu"]), sign(P["mean"]), interval(P["lo"], P["hi"]), less(e["roll+mu"], e["slip+mu"]))
text(r"better in <> of <> launches ($p=7\cdot10^{-56}$)", P["better"], P["n"]); true("p of the primary test", f"{P['p']:.0e}" == "7e-56"); true("16 launches without a scored forecast", 500 - P["n"] == 16 and has("In the other 16 launches"))
h = {k: np.nanmean(np.nanmean(np.array(load("outputs/step8/final_B_C_all_real.json")["errors"][k], float), 0), 0) for k in ("roll+mu", "slip+mu")}
text(r"0.2\,s ahead (<> against <><mm>) and 1.0\,s ahead (<> against <><mm>)", one(h["slip+mu"][0]), one(h["roll+mu"][0]), one(h["slip+mu"][2]), one(h["roll+mu"][2]))
k = s2["C, all_real, against KalmanNet"]; text("against KalmanNet the difference is $<>$<mm> <>", sign(k["mean"]), interval(k["lo"], k["hi"])); true("7 secondary tests confirmed", len(s2) == 7 and all(v["p_holm"] < .05 and v["hi"] < 0 for v in s2.values()))
text("the IMM has <><mm>, <><mm> more than the slip filter", one(e["imm+mu"]), one(np.nanmean(C["imm+mu"] - C["slip+mu"])))
text("The GRU has <><mm> even with 1850 launches, and KalmanNet, which has the rolling law, <><mm>", one(e["gru+1500"]), one(e["knet"])); text("On top of the rolling filter it reaches <><mm>", one(e["res(roll+mu)"]))
little = [v["little"] for n, v in S["network on the slip filter"].items() if "silent" not in n]; true("a network adds little in 12 of 12 cases", len(little) == 12 and all(little)); little = [v["little"] for n, v in S["network on the slip filter"].items() if "(test)" in n]; true("... and with the test for repeated pictures", len(little) == 3 and all(little))
A, D = ({n: float(np.nanmean(v)) for n, v in final(*c).items()} for c in (("A", "all_real"), ("C", "dropout_silent_noisy"))); text("than the rolling filter: <> against <><mm>", one(A["slip+mu"]), one(A["roll+mu"]))
text("the lead on C falls to <><mm>", one(-s2["C, dropout_silent_noisy"]["mean"])); text("(<> against <><mm>)", one(D["res(slip+mu)"]), one(D["slip+mu"]))
line = next(l for l in (root / "logs/step8_final_stats_without_catch.log").read_text().splitlines() if l.strip().startswith("slip+mu (test) ")); text("the slip filter falls to <><mm>, and the network then adds little again", re.findall(r"\d+\.\d", line)[0])

# ------------------------------------------------------------------------------------------------ real balls
R = load("outputs/real_ball_test/result.json"); p, q, M = R["primary"], list(R["secondary"].values()), R["means"]; z = np.load(root / "outputs/real_ball_test/result.npz"); match = z["match"]
text("it falls from <> to <><mm> (<> wall hits, 2026)", one(p["b"]), one(p["a"]), p["hits"])
text(r"<><mm> for the rolling filter and <><mm> for the slip filter, a difference of $<>$<mm> <> or $-<>$\,\%", one(p["b"]), one(p["a"]), sign(p["difference"]), interval(p["low"], p["high"]), less(p["b"], p["a"]))
text(r"better in <> of <> hits ($p=3\cdot10^{-18}$) and in <> of <> matches", p["hits_better"], p["hits"], p["matches_better"], p["matches"]); true("p of the real test", f"{p['p']:.0e}" == "3e-18"); true("5 secondary tests on real balls confirmed", len(q) == 5 and all(v["high"] < 0 and v["p"] < .01 for v in q))
by = lambda d: np.array([d[match == x].mean() for x in np.unique(match)]); d = z["E|slip+mu"][:, 1] - z["E|roll+mu"][:, 1]; true("sign-flip test over the 17 matches (all better: 2 of 2^17 sign patterns are as extreme)", len(by(d)) == 17 and (by(d) < 0).all() and f"{2 / 2 ** 17:.1e}" == "1.5e-05" and has(r"$p=1.5\cdot10^{-5}$"))
text("Against the IMM the difference is $<>$<mm> <>", sign(q[4]["difference"]), interval(q[4]["low"], q[4]["high"])); text("the error falls from <> to <><mm>, by $<>$<mm> <>", one(q[2]["b"]), one(q[2]["a"]), sign(q[2]["difference"]), interval(q[2]["low"], q[2]["high"]))
text("the slip filter has no lead (<> against <><mm>)", one(M["slip+mu (simulator B)"][1]), one(M["roll+mu (simulator B)"][1]))
k = R["also"]["0.5 s ahead, over the hit: slip+mu against roll+mu"]; text("no clear gain ($<>$<mm> <>)", sign(k["difference"]), interval(k["low"], k["high"])); T = doc("real_ball_test_results_2026-12-25.md")
text("changes the error of the rolling filter by $<>$<mm>", sign(M["roll+mu"][1] - M["roll"][1])); true("adaptive friction changes the slip filter by less than 0.1 mm", abs(M["slip+mu"][1] - M["slip"][1]) < .1 and has("that of the slip filter by less than 0.1<mm>"))
H = [x for _, x in hits()]; mid = lambda c: np.median([x[c] for x in H]); text(r"the ball leaves the wall with <>\,\% of its speed, and when it rolls again it has <>\,\%", whole(100 * mid("out")), whole(100 * mid("roll"))); text(r"The median speed towards the wall is <>\ms{}", two(mid("vn") / 1000))
true("extra hits that still slide", "+1.5 mm [−9.7, +16.6]" in T and "61 hits" in T and has("61 further hits") and has("$+1.5$<mm> $[-9.7,+16.6]$")); true("655 arrivals", "655 balls arrived" in T and has("655 balls arrived"))
T = doc("real_ball_test_design.md"); true("both results on the old hits", "−6.7 mm [−12.1, +2.5]" in T and "−12.2 mm [−18.5, −4.5]" in T and has("$-6.7$<mm> $[-12.1,+2.5]$") and has("$-12.2$<mm> $[-18.5,-4.5]$"))

# ------------------------------------------------------------------------------------------------ spin memory
B = "experiments/review_2026-12-25/"; c = load(B + "spinmem/cams.json"); k = c["all_real|C|keep-forget"]; text("keeping the spin lowers the error by <><mm> <>", one(-k["mean"]), interval(*k["interval"])); kf = {n: v for n, v in c.items() if n.endswith("|keep-forget")}
true("keeping is better in 15 of 15 cases, the rule is met in 14", len(kf) == 15 and all(v["mean"] < 0 for v in kf.values()) and sum(v["p"] < .05 and v["interval"][1] < 0 for v in kf.values()) == 14 and has("in all 15 combinations") and has("in 14 of them"))
share = {n: v["mean"] / (v["mean"] + c[n.replace("keep-forget", "forget-roll+mu")]["mean"]) for n, v in kf.items()}; bc = [v for n, v in share.items() if "|D|" not in n]; dd = [v for n, v in share.items() if "|D|" in n and "silent" not in n]
text(r"The memory explains <> to <>\,\% of the lead over the rolling filter on B and C, <> to <>\,\% on D", *(whole(100 * x) for x in (min(bc), max(bc), min(dd), max(dd)))); true("about half in the main case", 0.4 < share["all_real|C|keep-forget"] < 0.6)
keep = z["E|slip+mu"][:, 1]; d = keep - np.load(root / B / "spinmem/real_forget.npy")[:, 1]; true("about 70 % on real balls", 0.65 < d.mean() / (keep - z["E|roll+mu"][:, 1]).mean() < 0.75); T = doc("committee_review_2_2026-12-25.md")
text("On real balls the memory lowers the error by <><mm> $[-8.5,-4.8]$ in 2026, better in <> of <> matches", one(-d.mean()), (by(d) < 0).sum(), len(by(d))); true("interval of the memory on real balls", "[−8.5, −4.8]" in T)
num = lambda n: load(B + f"spinmem/numbers/{n}.json")["numbers"]["c_t"]; cs = [num(f"free_{x}_s{j}") for x in ("ideal", "noise", "all_real", "all_plane", "dropout_silent_noisy") for j in range(3)]; rs = [num(f"real_free_s{j}") for j in range(3)]
text("it learns $r=<>$ to <>, and on real balls <> to <>", *map(two, (min(cs), max(cs), min(rs), max(rs)))); d = np.load(root / B / "spinmem/real_free.npy")[:, 1] - keep; true("learning r changes less than 1.5 mm", max([abs(v["mean"]) for n, v in c.items() if n.endswith("keep-free")] + [abs(d.mean())]) < 1.5)

# ------------------------------------------------------------------------------------------------ development results
S5, S6 = "step5_results.md", "step6_results.md"; new = lambda s: [row(S5, s)[j] for j in (3, 6)]
no = sum((new(s) for s in ("nothing: it rolls", "slip at the launch", "friction at the walls", "small effects (speed", "everything except")), []); yes = sum((new(s) for s in ("spin memory|", "spin memory, launch slip, small", "spin memory, wall friction", "spin memory, launch slip, wall", "everything (=")), [])
text("the slip filter is better, by <> to <><mm>", whole(min(-x[0] for x in yes)), whole(max(-x[0] for x in yes))); text("it is worse, by <> to <><mm>", math.floor(min(x[0] for x in no)), math.ceil(max(x[0] for x in no))); true("no interval contains zero, 2 x 5 worlds", all(x[1] * x[2] > 0 for x in no + yes) and len(no) == len(yes) == 10)
w = [row(S5, s)[4][0] for s in ("ideal, after a bounce", "all_real, after a bounce", "ideal, after the launch", "all_real, after the launch")]
text(r"explains <>\,\% of the mean square of $\slip$ with the ideal and <>\,\% with the realistic camera. Between the start and the first bounce it explains only <> and <>\,\%", *map(whole, w))
true("16 % of the frames give 74 % of the gain", "slides in only 16 % of the frames, but these frames give 74 % of the gain" in doc(S5) and has(r"slides in 16\,\% of the scored times, but these times contribute 74\,\% of the gain"))
text(r"the rolling law still has an error of <><mm> at 0.5\,s, and the slip law <><mm>", one(row(S5, "Rolling law, numbers learned on B")[1][0]), one(row(S5, "Slip law, numbers learned on B")[1][0]))
a, f = row(S5, "25|"), row(S5, "350|"); text(r"has $<>\pm<>$<mm> on C (five random subsets), with 350 launches <><mm>. The rolling filter with all 350 launches has <><mm>, KalmanNet <><mm>, and the network on the rolling filter <><mm>", *map(one, (a[2][0], a[2][1], f[2][0], f[1][0], f[3][0], f[4][0])))
text("(<> against <><mm>)", one(row(S6, "Likelihood of the next")[2][0]), one(row(S6, "Forecast error at 0.5 s")[2][0]))
r0, tilt = row(S6, "as believed"), row(S6, "tilt 0.5"); lead = [-row(S6, n)[8][0] for n in ("delay −10", "delay +5", "delay +10", "delay +20", "rate 30", "rate 20", "rate 15", "noise + 5", "noise + 10")]; text("the lead of the slip filter stays between <> and <><mm>", math.floor(min(lead)), math.ceil(max(lead)))
worse = [tilt[j][0] - r0[j][0] for j in (1, 2, 3)]; text("the errors of the filters grow by <> to <><mm>", whole(min(worse)), whole(max(worse))); text("the difference shrinks to $<>$<mm> <>", sign(tilt[8][0]), interval(*tilt[8][1:]))
hr, ho, hk = (row(S6, s, i)[4][0] for s, i in (("Rolling filter roll+mu|53.7", 0), ("Slip filter slip+mu (believes", 0), ("Slip filter that knows", 0))); text("the advantage over the rolling filter fell to <><mm>; with the right inertia it was <><mm>", one(hr - ho), one(hr - hk))

# ------------------------------------------------------------------------------------------------ work on the limits (docs/limits_results_2026-12-25.md)
W = "limits_results_2026-12-25.md"; k, k9 = row(W, "10|"), row(W, "about 79"); text("the rolling filter has <><mm> and the slip filter <><mm>; learned on all of them, <> and <><mm>", one(k[1][0]), one(k[2][0]), one(k9[1][0]), one(k9[2][0]))
h = row(W, "hollow, realistic"); text("is learned from 5 launches of the new ball, the error is <><mm>, with the right number <><mm> (mean of ten random draws)", one(h[3][0]), one(h[4][0]))
q, r1 = row(W, "realistic|0.5° tilted, walls from 10 launches"), row(W, "realistic|camera is right"); true("rule for a turn chosen on 50 other launches", "was chosen on 50 *learning* launches of C" in doc(W) and has("the rule for a turn was chosen on 50 other launches")); text("the slip filter has <><mm> and the rolling filter <><mm>, almost as with the right camera", one(q[3][0]), one(q[2][0])); true("almost as with the right camera", max(q[3][0] - r1[3][0], q[2][0] - r1[2][0]) < 1.5)
text(r"on C and D <> to <>\,\% of the errors then lie inside the limit", *map(whole, row(W, "Slip|")[2][:2])); lam = [json.loads(x.read_text()) for x in (root / "outputs/limits/xkf/sim_A_all_real").glob("lam_s?.json")]
A0 = min((load(f"outputs/step3/A_all_real/roll+mu_s{j}.json") for j in range(3)), key=lambda r: r["train_error"]); text("both are equal (<> and <><mm>, realistic camera, 75 development launches)", one(np.nanmean(np.array(min(lam, key=lambda r: r["train_mm"])["error_mm"], float)[:, 1])), one(np.nanmean(np.array(A0["test_mm"], float)[:, 1])))
y = row(W, "for comparison, as in the paper"); true("the two tables of the document agree", row(W, "Our filter, as in the paper|")[1][0] == y[1][0]); text("differs from hit to hit (standard deviation <>)", two(row(W, "Every hall has its own restitution")[1][-1]))
# ------------------------------------------------------------------------------------------------ uncertainty, example, time, conclusion
nis = {x: load(B + f"nis/slip+mu_{x}.json") for x in ("ideal", "noise", "all_real", "all_plane", "dropout_silent_noisy")}; old = [v[s]["nis"] for v in nis.values() for s in "BCD"]; now = [v[s + "_new"]["nis"] for v in nis.values() for s in "CD"]
text("the slip filter has <> to <>.", two(min(old)), two(max(old))); text("On C and D the NIS is then <> to <>.", one(min(now)), one(max(now))); text("the assumed noise falls from <> to <><mm>", whole(nis["all_real"]["sigma_mm"]), whole(nis["all_real"]["sigma_new_mm"]))
true("the forecast changes by at most 0.3 mm", max(abs(v[s]["rms"] - v[s + "_new"]["rms"]) for v in nis.values() for s in "BCD") < .35); inn = {x: [100 * v[s + "_new"]["in95"] for s in "BCD"] for x, v in nis.items()}; every = sum(inn.values(), [])
text(r"Only <> to <>\,\% of the errors 0.5\,s ahead lie inside the 95\,\% limit of the slip filter, with the ideal camera <> to <>\,\%", *map(whole, (min(every), max(every), min(inn["ideal"]), max(inn["ideal"]))))
pick = lambda n: min((load(f"outputs/step3/B_all_real/{n}_s{j}.json") for j in range(3)), key=lambda r: r["train_error"])["numbers"]; s, ro = pick("slip+mu"), pick("roll+mu"); ex = s["e_wall"] - 2 * s["beta"]; t = 2 * 2 * (ex + 2 / 7) / (7 * s["mu_s"] * 9.81)
text(r"($e=<>$ at 2\ms{}), a ball with 2\ms{} leaves the wall with <>\,\% of its speed and rolls after <>\,s with <>\,\%", two(ex), whole(100 * ex), two(t), whole(100 * (5 / 7 * ex - 4 / 49))); text(r"in our comparison learned <>\,\%", whole(100 * (ro["e_wall"] - 2 * ro["beta"])))
r = load("experiments/real_ball/locked_numbers.json")["slip+mu"]; r = r.get("numbers", r); angle = [90 - math.degrees(math.acos(1 / (3.5 * r["mu_w"] * (1 + r["e_wall"] - r["beta"] * x)))) for x in (0.6, 4.6)]; text(r"($\mu_w=<>$)", two(r["mu_w"])); true(f"the contact stops sliding down to about 12 degrees (here {angle[0]:.1f} to {angle[1]:.1f})", 11 < min(angle) and max(angle) < 13 and has("less than about 12°"))
true("30 microseconds", "| **Slip filter `slip+mu`** | **18 µs** | **12 µs** |" in doc("step4_results.md") and has(r"about 30\,\textmu s on a laptop") and has(r"about 30\,\textmu s per image"))
text(r"by <>\,\% in a simulator with independent contact physics and by <>\,\% on 242 wall hits", less(e["roll+mu"], e["slip+mu"]), less(p["b"], p["a"])); text(r"($-<>$ against $-<>$\,\%)", less(p["b"], p["a"]), less(e["roll+mu"], e["slip+mu"]))
# ------------------------------------------------------------------------------------------------ catch test (logs/catch_mppi_final_table.log)
L = (root / "logs/catch_mppi_final_table.log").read_text().splitlines(); K = {}
for name, tex in (("slip filter (ours)", r"Slip filter $+\mu$"), ("IMM", r"IMM $+\mu$"), ("rolling filter", r"Rolling filter $+\mu$"), ("KalmanNet", "KalmanNet"), ("constant velocity", "Constant velocity")):
    v = next(l for l in L if l.startswith(name + "  "))[len(name):]; g = re.match(r"\s+([\d.]+) %.*?([\d.]+) %\s+[\d.]+ %\s+([\d.]+) s", v).groups(); K[name] = g; text(tex + r" & <>\,\% & <>\,\% & <>\,s", *g)
g = re.search(r"THE TEST: (\S+) \[(\S+), (\S+)\].*p = (\S+)", "\n".join(L)).groups(); d = [float(q) for q in g]; text(r"$<>$ points against the rolling filter $[<>,<>]$, exact one-sided sign-flip test $p=<>$", sign(d[0]), sign(d[1]), sign(d[2]), f"{d[3]:.3f}"); true("the catch test is called not confirmed", d[3] >= .05 and d[1] < 0 and has("not confirmed} (") and (has("was not statistically confirmed") or not BEFORE))
if BEFORE: text(r"(<> against <>\,\% of the balls lifted while rolling, $p=<>$)", K["slip filter (ours)"][0], K["rolling filter"][0], two(d[3]))
text("the <> count in which", re.search(r"(\d+) of them while still rolling", L[0]).group(1)); true("seven tests stay confirmed with Holm over 8", all(2 * r["p_holm"] < .05 for r in s2.values() if "p_holm" in r))
# ------------------------------------------------------------------------------------------------ second event (outputs/real_ball_2025/result.json)
R5 = load("outputs/real_ball_2025/result.json"); S5 = load("outputs/real_ball_2025/reading.json"); M5, P5, Q5, O5 = R5["means"], R5["primary"], list(R5["secondary"].values()), R5["also"]; arr = sum(S5[k]["arrivals"] for k in R5["test_matches"]); iv = lambda x: interval(x["low"], x["high"])
text("the next 20 were the test (<> arrivals, <> useful hits)", arr, R5["useful"]); text("(<> useful hits); the next", sum(S5[k]["useful"] for k in R5["learning_matches"])); text("The first <> matches of a random order", len(R5["learning_matches"])); text("Only 242 of 655 and <> of <> arrivals were useful", R5["useful"], arr); true("523 hits together", 242 + R5["useful"] == 523 and has("523 real wall hits"))
text("<><mm> for the rolling filter and <><mm> for the slip filter, a difference of $<>$<mm> <>, better in <> of <> hits with a forecast at 0.5\\,s and in <> of <> matches", one(P5["b"]), one(P5["a"]), sign(P5["difference"]), iv(P5), P5["hits_better"], P5["hits"], P5["matches_better"], P5["matches"]); true("primary and four secondary tests confirmed", P5["confirmed"] and len(Q5) == 4 and all(x["confirmed"] for x in Q5))
text("the slip filter leads by $<>$<mm> <>", sign(Q5[2]["difference"]), iv(Q5[2])); text("same additions ($<>$<mm> <>) and slightly better than the slip filter ($<>$<mm> <>; for hits faster than 1.5\\ms{} $<>$<mm> <>)", *(z for k in (1, 0, 3) for z in (sign(Q5[k]["difference"]), iv(Q5[k])))); h5 = lambda k: sign(O5[f"0.5 s ahead, {k}: ours against rolling"]["difference"])
text("largest after the hit ($<>$<mm>), but the slip filter also leads across the hit ($<>$<mm>) and before it ($<>$<mm>)", h5("after the hit"), h5("over the hit"), h5("hit comes later")); text("not better than the slip filter (<> against <><mm>)", one(M5["extended (2026)"]["useful"][1]), one(M5["ours (2026)"]["useful"][1])); true("not better 1.0 s ahead", O5["1.0 s ahead: extended against ours"]["difference"] > 0); text("needed 15 free hits; there were only <>", R5["sliding"][0])
text("<> instead of <><mm>", one(M5["ours (2026)"]["useful"][1]), one(M5["ours"]["useful"][1])); text("from <> to <><mm> (<> wall hits, 2025)", one(P5["b"]), one(P5["a"]), R5["useful"]); true("all 37 matches with useful hits", has("in all 37 matches with useful hits") and P5["matches_better"] == P5["matches"] == 20 and p["matches_better"] == p["matches"] == 17); text(r"lowered the error by <>\,\% on <> wall hits", less(P5["b"], P5["a"]), R5["useful"]); text(r"is larger ($-<>$\,\%)", less(P5["b"], P5["a"]))
for n, k in ((r"Rolling $+\,\mu$", "rolling"), (r"\quad with hops, camera view", "rolling + hop"), (r"Slip $+\,\mu$ (main)", "ours"), (r"\quad extended", "extended")): text(n + " & <>" * 6 + r" \\", *(one(x) for q in (k, k + " (2026)") for x in M5[q]["useful"][:3]))
G5 = (root / "logs/real_ball_2025_memory.log").read_text(); fg = lambda a, b, w: float(re.search(rf"{a} against {b}, {w}: (\S+) \[", G5).group(1)); f5 = re.search(r"forgets\s+\[\s*(\S+)\s+(\S+)", G5).group(2)
text("Its error is <><mm>. So the spin memory explains <> of the <><mm>, or <>\\,\\%", f5, one(-fg("ours, tested", "forgets", "0.5 s")), one(-P5["difference"]), whole(100 * fg("ours, tested", "forgets", "0.5 s") / P5["difference"])); true("across the hit the memory explains the whole lead", fg("ours, tested", "forgets", "over the hit") <= fg("ours, tested", "rolling", "over the hit")); true("before the hit mostly the sliding phase", fg("forgets", "rolling", "hit comes later") / fg("ours, tested", "rolling", "hit comes later") > .6)
SL = load("outputs/real_ball_sliding/result.json"); a1, a2 = SL["tests"]["1"], SL["tests"]["2"]
text("They contain <> such free balls in <> matches", SL["balls"], a1["matches"]); text("The extended filter has <><mm>, the rolling filter with the same additions <><mm> ($<>$<mm> <>) and the slip filter <><mm> ($<>$<mm> <>)", one(a1["a"]), one(a1["b"]), sign(a1["difference"]), iv(a1), one(a2["b"]), sign(a2["difference"]), iv(a2))
text("Both differences are confirmed ($p=<>$ and $p=<>$ after Holm)", f"{a1['holm']:.3f}", f"{a2['holm']:.4f}"); true("both sliding tests confirmed; not better 1.0 s ahead", a1["confirmed"] and a2["confirmed"] and SL["means"]["extended"][2] > SL["means"]["rolling + hop"][2])
mm = re.search(r"ours, tested against forgets, 0.5 s: (\S+) \[(\S+), (\S+)\], (\d+) of (\d+)", G5).groups(); text("and by <><mm> <> in 2025, better in <> of <> matches", one(-float(mm[0])), interval(float(mm[1]), float(mm[2])), mm[3], mm[4])
sh = [load(f"outputs/real_ball_2025/memory/learns_s{j}.json")["numbers"]["c_t"] for j in range(3)]; text("0.71 to 0.76 (2026) and <> to <> (2025)", f"{min(sh):.2f}", f"{max(sh):.2f}"); true("learned share against 1, 2025: below 1.5 mm", abs(fg("learns r", "ours, tested", "0.5 s")) < 1.5)
by = np.array([x[1] for x in P5["by_match"].values()]); true("sign-flip test 2025, match as the unit", (by < 0).all() and len(by) == 20 and f"{2 * 0.5 ** 20:.1e}" == "1.9e-06" and has(r"$p=1.9\cdot10^{-6}$")); n5 = min((load(f"outputs/real_ball_2025/learned/none_s{j}.json") for j in range(3)), key=lambda r: r["train_mm"])["numbers"]; text(r"a small one ($\mu_w=<>$)", f"{n5['mu_w']:.2f}"); true("beta 2025 at its limit", n5["beta"] == 0)
SE = re.findall(r"slip/speed (\S+)  slip", (root / "logs/review_slip_estimate.log").read_text()); true("estimated slip around real hits", SE == ["0.00", "0.00", "0.00", "0.83", "0.30", "0.00", "0.00"]); text(r"<>\,\% of the speed of the ball directly after it (0.03 to 0.10\,s), <>\,\% between", whole(100 * float(SE[3])), whole(100 * float(SE[4])))
F5 = (root / "logs/real_ball_2025_fair.log").read_text(); fr = lambda n: re.search(rf"^   {re.escape(n)}\s+\[\s*(\S+)\s+(\S+)\s+(\S+)", F5, re.M).groups(); one5 = lambda v: f"{float(v):.1f}"; iw = re.search(r"ours against IMM\+mu: (\S+) \[(\S+), (\S+)\], (\d+) of (\d+)", F5).groups()
text(r"it has <><mm>; the slip filter is better by $<>$<mm> <> and in <> of <> matches", one5(fr("IMM+mu")[1]), sign(float(iw[0])), interval(float(iw[1]), float(iw[2])), iw[3], iw[4]); text("Even with this unfair help it has <><mm>", one5(fr("rolling, learned on the test hits")[1])); text(r"IMM $+\,\mu$ (after the test) & <> & <> & <> &", *map(one5, fr("IMM+mu")))
T5 = [[c.strip() for c in l.split("&")] for l in RAW5[RAW5.index("Learned on 2025}"):RAW5.index("The primary test is confirmed: 94.0")].split("\\\\") if l.count("&") == 6 and "Method" not in l]
true("Table 5: bold is the smallest of each column", len(T5) == 5 and all([j for j, l in enumerate(T5) if "textbf" in l[c]] == [min((float(re.search(r"\d+\.\d", l[c])[0]), j) for j, l in enumerate(T5) if re.search(r"\d", l[c]))[1]] for c in range(1, 7)))
text("it reaches <><mm>, <><mm> more than the slip filter", one(e["res(roll+mu)"]), one(e["res(roll+mu)"] - e["slip+mu"]))
RJ = Path(os.environ.get("CATCH2_JSON", root / "outputs/catch_mppi_2/result.json")); true("second catch test: text filled in exactly when a result exists", BEFORE != RJ.exists())
if RJ.exists(): C2R = json.loads(RJ.read_text()); m2 = C2R["means"]; text(r"In <> of them the planner with perfect knowledge lifts the rolling ball. The slip filter lifts <>\,\% of these balls while they roll, the rolling filter <>\,\%", C2R["count"], one(100 * m2["slip+mu"]["motion"]), one(100 * m2["roll+mu"]["motion"])); true("second catch test: verdict", has("The advantage is confirmed.") == C2R["primary"]["confirmed"] and has("The advantage is again not confirmed.") != C2R["primary"]["confirmed"])
if RJ.exists() and "CATCH2_JSON" not in os.environ:
    L2 = (root / "logs/catch_2_result.log").read_text(); nv = re.findall(r"never closed\s+(\S+) %", L2); fl = re.findall(r"the floor (\d+)", L2); se = re.findall(r"touches itself (\d+)", L2); sp = re.search(r"at the grasp (\S+) / (\S+) / (\S+) m/s", L2).groups()
    text(r"the median is <>\ms{}, and 90\,\% lie between <> and <>\ms{}. The hand never closes in <>\,\% of the runs with the slip filter, <>\,\% with the rolling filter and <>\,\% with the IMM. The arm touches the floor in <> of the <> runs of each filter and itself in at most <>", sp[1], sp[0], sp[2], *nv, fl[0], 3 * C2R["count"], max(map(int, se))); true("same number of floor contacts", len(set(fl)) == 1)
print(f"{N[0]} checks, {len(BAD)} wrong"); sys.exit(bool(BAD))
