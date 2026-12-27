"""Spin memory of the filter off / on / learned, for all 5 cameras and 3 starts (second committee review, section 3, reason 3).

Rules, written before the runs (2026-12-25, user's OK 17:10):
- forget: after every bounce the spin is multiplied by 0.   free: by r, and r is learned (start 0.5, limits -0.3 and 1.5; starts 1 and 2 are the usual random
  changes of all numbers).   keep: r = 1 = the filter of the paper; its numbers come from outputs/step3 (same learning program, launches, batches and starts).
- Learned on the 350 training launches of B.  Of the 3 starts the one with the lowest LEARNING error counts, as for all filters.  All 3 starts are printed.
- Tested on the development launches (validation and test part) of B (150), C (150) and D (rendered pictures, 126 launches that never come near the arm base).
  The launches of the final test are not touched.
- Main question: keep against forget on C, camera all_real, 0.5 s ahead.  One-sided Wilcoxon p < 0.05 AND the 95 % interval below zero = "the memory helps".
  All other numbers describe.  95 % intervals: bootstrap over launches (20 000 draws, percentiles).
- Everything is reported, whatever comes out.
Usage (from ball_estimation/):  cams.py learn forget|free COND [STEPS]     then     cams.py table"""
import sys, json, time
import numpy as np
from pathlib import Path
S = "experiments/review_2026-12-25/spinmem"; sys.path.insert(0, S); import slipkf as K; assert "spinmem" in K.__file__
A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = ["experiments", "."]
if "free" in A: K.SPEC["c_t"] = (0, .5, -.3, 1.5, "all")
import step_10b_learn as L
assert L.K is K; OUT = Path(S) / "numbers"; L.SETS["D"] = "raw_60hz_d_dev"; free_of_box = json.loads(Path("outputs/raw_60hz_d_dev_computed/free_of_box.json").read_text()); HS = ("0.2", "0.5", "1.0")
ids = lambda s: [i for i in L.SPLIT["val"] + L.SPLIT["test"] if s != "D" or i in free_of_box]
records = lambda s, c: [L.apply_condition(L.CAM, np.load(f"outputs/{L.SETS[s]}/launch_{i:04d}.npz"), L.CONDITIONS[c], 1000 + i) for i in ids(s)]


def learn(what, cond, steps):
    OUT.mkdir(exist_ok=True); D, D3, tr, va, te = L.load("B", cond, 350)
    for j in range(3):
        p = OUT / f"{what}_{cond}_s{j}.json"
        if p.exists() and steps == 200: continue
        t = time.time(); v, on, r = L.learn(D, tr, va, "slip+mu", j, steps, 0.08, 1); th = K.to_params(v, on)
        if steps == 200: p.write_text(json.dumps(dict(what=what, cond=cond, start=j, steps=steps, train_error=r["train_error"], at_bound=r["at_bound"], skipped=r["skipped_steps"], seconds=round(time.time() - t), numbers={k: float(x) for k, x in th.items() if x})))
        print(f"{what} {cond} start {j}: learning error {1000 * r['train_error']:.2f} mm, r = {th['c_t']:.3f}, at a limit {r['at_bound']}, skipped {r['skipped_steps']} ({time.time() - t:.0f} s)", flush=True)


def boot(d, n=20000):
    d = d[np.isfinite(d)]; r = np.random.default_rng(7); m = np.concatenate([d[r.integers(0, len(d), (2000, len(d)))].mean(1) for _ in range(n // 2000)]); return d.mean(), *np.percentile(m, [2.5, 97.5])


def table():
    from scipy.stats import wilcoxon
    import immkf as I
    best = lambda folder, f, c: min((json.load(open(f"outputs/{folder}/B_{c}/{f}_s{j}.json")) for j in range(3)), key=lambda r: r["train_error"])["numbers"]
    mine = lambda w, c: [json.loads((OUT / f"{w}_{c}_s{j}.json").read_text()) for j in range(3)]; res, E = {}, {}
    for c in L.CONDS:
        F, R = mine("forget", c), mine("free", c); f, r = (min(x, key=lambda q: q["train_error"]) for x in (F, R)); q = best("step3", "slip+mu", c)
        print(f"\n=== {c}: learned share of the spin that survives a bounce: r = {r['numbers']['c_t']:.3f} (3 starts: {', '.join('%.3f' % x['numbers']['c_t'] for x in R)}); learning error (mm): forget {1000 * f['train_error']:.1f}, free {1000 * r['train_error']:.1f}", flush=True)
        for s in "BCD":
            D = K.make_data(records(s, c), L.HS3, L.prepare); e = lambda n, slip=True: 1000 * K.launch_rms(n, D, L.GEO, slip, threads=3)
            M = {"roll+mu": e(best("step3", "roll+mu", c), False), "imm+mu": 1000 * I.launch_rms(best("step3_opponents", "imm+mu", c), D, L.GEO, False, threads=3), "forget": e(f["numbers"]), "keep": e(q | {"c_t": 1.0}), "free": e(r["numbers"])}
            for m, v in M.items(): E[f"{c}|{s}|{m}"] = v
            old = Path(f"outputs/step4/B_{'Dr' if s == 'D' else s}_test.json"); chk = ""
            if old.exists():
                J = json.loads(old.read_text()); w = [ids(s).index(i) for i in J["ids"]]; g = J["conditions"].get(c, {}); chk = "; difference to the files of step 4: " + ", ".join(f"{m} {np.nanmax(np.abs(M[k][w] - np.array(g[m][0], float))):.0e}" for k, m in (("roll+mu", "roll+mu"), ("imm+mu", "imm+mu"), ("keep", "slip+mu")) if m in g)
            print(f"  {s} ({np.isfinite(M['keep'][:, 1]).sum()} launches): " + ", ".join(f"{m} {np.nanmean(v[:, 1]):.1f}" for m, v in M.items()) + f" | other starts: forget {', '.join('%.1f' % np.nanmean(e(x['numbers'])[:, 1]) for x in F)}; free {', '.join('%.1f' % np.nanmean(e(x['numbers'])[:, 1]) for x in R)}{chk}")
            for a, b in (("keep", "forget"), ("free", "forget"), ("keep", "free"), ("forget", "roll+mu"), ("forget", "imm+mu")):
                d = M[a] - M[b]; row = []
                for h in range(3): m, lo, hi = boot(d[:, h]); row.append(f"{HS[h]} s {m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
                x = d[np.isfinite(d[:, 1]), 1]; p = wilcoxon(x, alternative="less").pvalue; print(f"      {a} - {b}: " + "; ".join(row) + f"; 0.5 s: better in {(x < 0).sum()} of {len(x)}, p = {p:.1e}")
                res[f"{c}|{s}|{a}-{b}"] = dict(mean=float(x.mean()), interval=[float(y) for y in boot(x)[1:]], p=float(p), better=int((x < 0).sum()), n=len(x))
            g, lost = np.nanmean(M["roll+mu"][:, 1]) - np.nanmean(M["keep"][:, 1]), np.nanmean(M["forget"][:, 1]) - np.nanmean(M["keep"][:, 1]); print(f"      share of the gain over roll+mu that is lost without the memory: {100 * lost / g:.0f} %", flush=True)
    np.savez_compressed(f"{S}/cams.npz", **E); Path(f"{S}/cams.json").write_text(json.dumps(res, indent=0))
    m = res["all_real|C|keep-forget"]; print(f"\nMAIN QUESTION (C, all_real, 0.5 s): keep - forget {m['mean']:+.1f} mm [{m['interval'][0]:+.1f}, {m['interval'][1]:+.1f}], p = {m['p']:.1e}, better in {m['better']} of {m['n']}: {'the memory helps' if m['p'] < .05 and m['interval'][1] < 0 else 'NOT confirmed'}")


if A[0] == "learn": learn(A[1], A[2], int(A[3]) if len(A) > 3 else 200)
else: table()
