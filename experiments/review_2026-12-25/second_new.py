"""Second, independent computation of the statistics in result.json, from the errors in result.npz (simple code of its own).  Usage: second_new.py FOLDER"""
import sys, json, math, random
import numpy as np
f = sys.argv[1]; z = np.load(f + "/result.npz"); R = json.load(open(f + "/result.json")); m = [str(x) for x in z["match"]]; RIVAL = "imm"
E, P, W = (lambda n: z["E|" + n]), (lambda n: z["P|" + n]), z["law"]
def wilcoxon_less(d):
    d = [x for x in d if x != 0]; n = len(d); o = sorted(range(n), key=lambda i: abs(d[i])); r = [0.0] * n; i = 0; tie = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[o[j + 1]]) == abs(d[o[i]]): j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2 + 1
        tie += (j - i + 1) ** 3 - (j - i + 1); i = j + 1
    w = sum(r[i] for i in range(n) if d[i] > 0); return 0.5 * math.erfc(-(w - n * (n + 1) / 4) / math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - tie / 48) / math.sqrt(2))
def second(a, b):
    x = [(float(u) - float(v), k) for u, v, k in zip(a, b, m) if math.isfinite(u) and math.isfinite(v)]; g = {}
    for d, k in x: g.setdefault(k, []).append(d)
    s = [(sum(v), len(v)) for v in g.values()]; rnd = random.Random(11); B = []
    for _ in range(20000): q = [s[int(rnd.random() * len(s))] for _ in s]; B.append(sum(t for t, _ in q) / sum(c for _, c in q))
    B.sort(); return dict(n=len(x), d=sum(d for d, _ in x) / len(x), lo=B[500], hi=B[19500], p=wilcoxon_less([d for d, _ in x]), better=sum(d < 0 for d, _ in x), mb=sum(t < 0 for t, _ in s), M=len(s))
pairs = {"primary": (E("slip+mu")[:, 1], E("roll+mu")[:, 1]), "1": (E("slip+mu")[:, 0], E("roll+mu")[:, 0]), "2": (E("slip")[:, 1], E("roll")[:, 1]), "3": (P("slip+mu")[:, 2], P("roll+mu")[:, 2]), "4": (W[:, 1], W[:, 0]), "5": (E("slip+mu")[:, 1], E(RIVAL)[:, 1])}
prog = {"primary": R["primary"]} | {k[:1]: v for k, v in R["secondary"].items()}; got = {k: second(*v) for k, v in pairs.items()}
order = sorted("12345", key=lambda k: got[k]["p"]); big = 0
for r, k in enumerate(order): big = max(big, (5 - r) * got[k]["p"]); got[k]["holm"] = min(1, big)
ok = True
for k, s in got.items():
    v = prog[k]; c = s["p"] < 0.05 and s["hi"] < 0 if k == "primary" else s["holm"] < 0.05 and s["hi"] < 0; same = c == v["confirmed"] and abs(s["d"] - v["difference"]) < 1e-6 and (s["n"], s["better"], s["M"], s["mb"]) == (v["hits"], v["hits_better"], v["matches"], v["matches_better"]); ok &= same
    print(f"{k:8s} program {v['difference']:+7.2f} [{v['low']:+.2f}, {v['high']:+.2f}] p {v['p']:.1e} {'confirmed' if v['confirmed'] else 'NOT'}   second way {s['d']:+7.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] p {s['p']:.1e}{'' if k == 'primary' else ' Holm ' + format(s['holm'], '.1e')} {'confirmed' if c else 'NOT'}   same decision, difference and counts: {same}")
print("all the same:", ok)
