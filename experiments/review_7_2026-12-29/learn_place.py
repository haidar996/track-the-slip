"""Review 7: the constants of the filters with an uncertain place of the wall (sig_p, Payne et al. 2022, see wall_place.py), learned with the SAME program as the main filters: step_10b_learn.learn, 200 steps, 3 generic starts, the start with the smallest
learning error counts, goal = error 0.5 s ahead, all learning hits in every step.  ONLY the learning hits: 2026 (90) and 2025 (40).  sig_p starts at 20 mm (times the random factor of the start, like the other constants).
Versions: slip, rolling (without sig_p, only to check that this program finds the published constants again); slip+place, rolling+place, constant+place (constant slip after a bounce, the rival of docs/constant_slip_test_design.md).
Run from ball_estimation/:  python3 -W ignore -B experiments/review_7_2026-12-29/learn_place.py run WORKERS   |   ... show"""
import os; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import sys, json, time; sys.dont_write_bytecode = True; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
from pathlib import Path
from multiprocessing import Pool
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]; OUT = R / "outputs/review_7/learned"; sys.path.insert(0, str(HERE)); import slipkf as K; assert "review_7" in K.__file__
sys.path[1:1] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import numpy as np, path_fit as Q, step_10b_learn as S10
assert S10.K is K and Q.K is K; S10.GEO = Q.RD.GEO; K._core.slipkf_place(1); PLAIN = dict(K.SPEC)
VERS = ("slip", "rolling", "slip+place", "rolling+place", "constant+place")


def setup(v):
    """Which constants are learned, and the law after a bounce."""
    K.SPEC.update(PLAIN); g = {"sig_p": "all" if v.endswith("place") else "off"} | (dict(c_t="all", mu_w="off", rho_n="all", rho_t="all") if v.startswith("constant") else {})
    for n, x in g.items(): K.SPEC[n] = (*K.SPEC[n][:4], x)
    K._core.slipkf_mode(1 if v.startswith("constant") else 0); return "roll+mu" if v.startswith("rolling") else "slip+mu"


def errors(v, th, D, hs=1): setup(v); e = 1000 * K.launch_rms(th, D, Q.RD.GEO, not v.startswith("rolling"), threads=1); return e[:, 0] if hs == 1 else e


def job(a):
    year, v, j = a; out = OUT / f"{year}_{v}_s{j}.json"
    if out.exists(): return f"{year} {v} start {j}: there"
    H, _ = Q.event(year, "learn"); D = Q.RD.build(H, (0.5,))[0]; f = setup(v); S10.BATCH = len(H); t = time.time(); ids = np.arange(len(H)); vec, on, r = S10.learn(D, ids, ids, f, j, 200, 0.08, 1); th = K.to_params(vec, on)
    out.write_text(json.dumps(dict(year=year, version=v, start=j, n_train=len(H), train_error=r["train_error"], at_bound=r["at_bound"], skipped=r["skipped_steps"], numbers={k: float(th[k]) for k, o in zip(K.NAMES, on) if o}, seconds=time.time() - t), indent=1)); return f"{year} {v} start {j}: learning error {1000 * r['train_error']:.1f} mm, {len(json.loads(out.read_text())['numbers'])} constants, at bound {r['at_bound']}, {time.time() - t:.0f} s"


def best(year, v): return min((json.loads((OUT / f"{year}_{v}_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_error"])


if __name__ == "__main__" and ARG[0] == "run":
    OUT.mkdir(parents=True, exist_ok=True); J = [(y, v, j) for y in ("2026", "2025") for v in VERS for j in range(3)]; t0 = time.time()
    with Pool(int(ARG[1])) as p:
        for n, x in enumerate(p.imap_unordered(job, J), 1): print(f"{n}/{len(J)} {x}   {(time.time() - t0) / 60:.1f} min", flush=True)
if __name__ == "__main__" and ARG[0] == "show":
    old = {("2026", "slip"): R / "outputs/real_ball/learned_v2/slip+mu_foldall_s{}.json", ("2026", "rolling"): R / "outputs/real_ball/learned_v2/roll+mu_foldall_s{}.json", ("2025", "slip"): R / "outputs/real_ball_2025/learned/none_s{}.json", ("2025", "rolling"): R / "outputs/real_ball_2025/learned/roll_s{}.json"}
    for y in ("2026", "2025"):
        for v in VERS:
            r = best(y, v); all3 = [1000 * json.loads((OUT / f"{y}_{v}_s{j}.json").read_text())["train_error"] for j in range(3)]; q = [json.loads(Path(str(old[y, v]).format(j)).read_text()) for j in range(3)] if (y, v) in old else []
            print(f"{y} {v:15s} learning error of the 3 starts " + " / ".join(f"{x:.1f}" for x in all3) + (" (published " + " / ".join(f"{x['train_mm'] if 'train_mm' in x else 1000 * x['train_error']:.1f}" for x in q) + ")" if q else "") + ";  " + ", ".join(f"{k} {x:.3g}" for k, x in r["numbers"].items() if k in ("sigma", "q", "sig_b", "sig_w", "q_w", "sig_p", "mu_s", "mu_w", "e_wall", "rho_n", "rho_t", "c_t")))
