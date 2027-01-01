"""All methods on the same real hits, with CORRECTED programs: the twin of the table that all_methods_2026-12-29/all_methods.py makes for the tested programs (2027-01-01, after an outside review asked for it).
Nothing is learned, chosen or forecast here: stored errors per hit are put side by side.
  filters     corrected programs, constants as tested: outputs/crossing_time/{main,imm,forgets,extended}.npz, key "...|limited"
  path fit    filter until the fifth picture after the hit, then the fit: outputs/corrected_programs/real/main.npz, key "...|then fit|corrected|published|..."
  networks    learned again on the corrected filters: outputs/corrected_networks/real_corrected/, with many hits the way to learn that has the smaller validation error (networks.py)
Checks before anything is printed: the same program with the tested errors gives outputs/all_methods/real.json exactly; the corrected values agree with both result files of the repetition.
Run from ball_estimation/ (seconds):  python3 -W ignore -B experiments/corrected_programs_2026-12-30/all_methods_corrected.py          ->  outputs/corrected_programs/all_methods.json"""
import os; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import json, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]; import real_test as T
load = lambda p: np.load(R / p, allow_pickle=True); read = lambda p: json.loads((R / p).read_text()); CT, N = "outputs/crossing_time/", "outputs/corrected_networks/real_corrected/"
TESTED, STORED, F, NET, FIT = load("outputs/all_methods/real.npz"), read("outputs/all_methods/real.json"), read("outputs/corrected_programs/result.json"), read("outputs/corrected_networks/result.json"), load("outputs/corrected_programs/real/main.npz"); Z = {k: v for p in ("main", "imm", "forgets", "extended") for k, v in load(CT + p + ".npz").items()}
half = lambda e: np.c_[np.full(len(e), np.nan), e, np.full(len(e), np.nan)]          # path fit: only 0.5 s ahead
answer = lambda q: "better" if q["high"] < 0 else "worse" if q["low"] > 0 else "no clear difference"
def near(a, b, what): d = max(abs(x - y) for x, y in zip(a, b)); assert d < 1e-3, (what, d)


def table(E, m):
    """Mean error 0.2 / 0.5 / 1.0 s ahead and difference to the rolling filter 0.5 s ahead (bootstrap over whole matches, as in the tests)."""
    o = dict(mean={k: [None if np.isnan(v).all() else float(np.nanmean(v)) for v in e.T] for k, e in E.items()}, against_rolling={})
    for k in E:
        if k != "rolling": c = T.compare(E[k][:, 1], E["rolling"][:, 1], m); o["against_rolling"][k] = {q: float(c[q]) for q in ("difference", "low", "high")} | dict(answer=answer(c))
    return o


OUT = {}
for y, few in (("2026", "90"), ("2025", "40")):
    m = TESTED[f"{y}|match"]; names = [k.split("|")[1] for k in TESTED.files if k.startswith(y) and not k.endswith("|match")]; way = NET["real"][y]["way"]["corrected"]["chosen"]; filters = ("rolling", "imm", "forgets", "constant", "ours", "extended")
    E = {k: Z[f"{y}|{k}|limited"][:, :3] for k in filters} | {"rolling, then fit": half(FIT[f"{y}|then fit|corrected|published|rolling"]), "ours, then fit": half(FIT[f"{y}|then fit|corrected|published|ours"]),
        "network on rolling, few": load(f"{N}{y}_{few}.npy"), "network on rolling, many": load(f"{N}{y}_{way['roll']}.npy").mean(0), "network on ours, few": load(f"{N}{y}_own_slip.npy").mean(0), "network on ours, many": load(f"{N}{y}_{way['slip']}_slip.npy").mean(0)}
    assert set(E) == set(names) and all(E[k].shape == TESTED[f"{y}|{k}"].shape for k in names), set(E) ^ set(names); E = {k: E[k] for k in names}
    old = table({k: TESTED[f"{y}|{k}"] for k in names}, m); new = table(E, m); ref = STORED[y]
    for k in names:          # the method: the same program repeats the table of the tested programs
        near([v or 0 for v in old["mean"][k]], [v or 0 for v in ref["mean"][k]], k)
        if k != "rolling": near([old["against_rolling"][k][q] for q in ("difference", "low", "high")], [ref["against_rolling"][k][q] for q in ("difference", "low", "high")], k)
    for k in filters:          # the corrected values: the two result files of the repetition
        near(new["mean"][k], F["real"][y]["means"]["corrected"][k], k)
        if k != "rolling": near([new["against_rolling"][k][q] for q in ("difference", "low", "high")], [F["comparisons"][f"{y}: {k} - rolling"]["corrected"][q] for q in ("difference", "low", "high")], k)
    for k in ("ours", "rolling"): near([new["mean"][f"{k}, then fit"][1]], [F["real"][y]["then fit"]["corrected"][k]], k)
    for k in [k for k in names if k.startswith("network")]:
        n = k.replace("ours", "slip"); near(new["mean"][k], NET["real"][y]["mean"]["corrected"][n], k); near([new["against_rolling"][k][q] for q in ("difference", "low", "high")], [NET["real"][y]["compare"][f"{n} minus rolling, 0.5 s"]["corrected"][q] for q in ("difference", "low", "high")], k)
    OUT[y] = new | dict(hits=len(m), changed=[k for k in new["against_rolling"] if new["against_rolling"][k]["answer"] != old["against_rolling"][k]["answer"]])
    print(f"===== {y}: {len(m)} hits.  Mean error 0.2 / 0.5 / 1.0 s ahead, tested -> corrected; difference to the rolling filter 0.5 s ahead, corrected")
    for k in names:
        c = new["against_rolling"].get(k); print(f"   {k:26s}" + "  ".join("      --      " if a is None else f"{a:5.1f} -> {b:5.1f}" for a, b in zip(old["mean"][k], new["mean"][k])) + ("" if c is None else f"   {c['difference']:+6.1f} [{c['low']:+.1f}, {c['high']:+.1f}] {c['answer']}" + ("   <== CHANGED" if k in OUT[y]["changed"] else "")))
    print("   smallest error of each column:", ", ".join(min((k for k in names if new["mean"][k][j] is not None), key=lambda k: new["mean"][k][j]) for j in range(3)), "| changed answers against the rolling filter:", OUT[y]["changed"] or "none")
(R / "outputs/corrected_programs/all_methods.json").write_text(json.dumps(OUT, indent=1)); print("all checks passed; written: outputs/corrected_programs/all_methods.json")
