"""AFTER the evaluation, an analysis and no test: where does the gain on RoboCup 2025 come from?  The slip filter that forgets the spin at every bounce (r = 0) learns on the same 40 hits (three starts) and is compared on the 281 test hits.
Same program as review_2026-12-25/spinmem (there on 2026).  Run from ball_estimation/: python3 -W ignore -B experiments/real_ball_2025/memory25.py"""
import sys, json, types; sys.dont_write_bytecode = True; sys.argv = sys.argv[:1]
from pathlib import Path
R = Path(__file__).resolve().parents[2]; S = R / "experiments/review_2026-12-25/spinmem"; sys.path[:0] = [str(S)]
import slipkf as K; assert "spinmem" in K.__file__
sys.path[:0] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import numpy as np, step_10b_learn as L, real_data as RD, real_test as T
NEW = R / "outputs/real_ball_2025"; J = json.loads((NEW / "result.json").read_text())
class names:
    def __init__(s, keep): s.keep = keep
    def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(s.keep) if (Path(p).parent / f"{k}.npz").exists()]
RD.OFFSET = J["offset_mm"]; load = lambda k: (setattr(RD, "glob", names(k)), RD.load_hits(NEW))[1]; HL, H = load(J["learning_matches"]), load(J["test_matches"]); z = np.load(NEW / "result.npz", allow_pickle=True); u = z["kind"] == 0; m = z["match"][u]; assert [h["match"] for h in H] == list(m)
L.GEO = RD.GEO; D = RD.build(HL, (0.5,))[0]; tr = np.arange(len(HL)); L.BATCH = len(tr); W = [RD.build(H, (0.2, 0.5, 1.0))[0]] + [RD.build(H, (0.5,), w)[0] for w in T.PARTS.values()]; E = {}
SPEC = K.SPEC["c_t"]
for name in ("forgets", "learns r"):                                                            # c_t is the share r of the spin after a bounce; not learned = 0 = forgets
    K.SPEC["c_t"] = (0, .5, -.3, 1.5, "all") if name == "learns r" else SPEC; best = None; out = NEW / "memory"; out.mkdir(exist_ok=True)
    for j in range(3):
        f = out / f"{name.split()[0]}_s{j}.json"
        if not f.exists(): v, on, r = L.learn(D, tr, tr, "slip+mu", j, 200, 0.08, 1); f.write_text(json.dumps(dict(train_mm=1000 * r["train_error"], numbers={k: float(x) for k, x in K.to_params(v, on).items()})))
        q = json.loads(f.read_text()); print(name, j, round(q["train_mm"], 1), "r =", round(q["numbers"]["c_t"], 2), flush=True); best = q if best is None or q["train_mm"] < best["train_mm"] else best
    E[name] = np.concatenate([1000 * K.launch_rms(best["numbers"], d, RD.GEO, True, threads=1) for d in W], 1)
q = json.loads((NEW / "learned/none_s0.json").read_text()); q = min((json.loads((NEW / f"learned/none_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_mm"])["numbers"]; e = 1000 * K.launch_rms({k: v for k, v in q.items() if k in K.SPEC} | {"c_t": 1.0}, W[0], RD.GEO, True, threads=1); print("check: r = 1 is the tested filter, largest difference (mm):", f"{np.nanmax(np.abs(e - z['E|ours'][u])):.1e}")
E["rolling"], E["ours, tested"] = (np.concatenate([z["E|" + n][u], z["P|" + n][u]], 1) for n in ("rolling", "ours")); col = ["0.2 s", "0.5 s", "1.0 s", *T.PARTS]; print("mean error (mm):", col); [print(f"   {n:14s}", np.nanmean(e, 0).round(1)) for n, e in E.items()]
for a, b in (("ours, tested", "forgets"), ("forgets", "rolling"), ("learns r", "ours, tested"), ("ours, tested", "rolling")):
    for j, c in enumerate(col): r = T.compare(E[a][:, j], E[b][:, j], m); print(f"   {a} against {b}, {c}: {r['difference']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}], {r['matches_better']} of {r['matches']} matches")
