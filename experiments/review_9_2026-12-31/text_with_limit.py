"""Does section 4.4 of the paper, as it stands since 2026-12-31, describe the CORRECTED programs?
Since then the text says that the time since an impact is "at most one time step"; the tested programs lacked this limit (docs/known_error_impact_time.md).
The program that was written from the text alone (experiments/review_paper_2026-12-27/from_the_paper.py) gets this limit, in memory only, and its error of every real hit
(0.5 s ahead, constants of the locked tests) is compared with the stored errors of the corrected and of the tested programs (outputs/crossing_time/main.npz).
A check of the description with fixed constants: nothing is learned or chosen, no new test.

usage, from ball_estimation/ (about 25 seconds, 2 processes):   python3 -W ignore -B experiments/review_9_2026-12-31/text_with_limit.py | tee logs/review9_text_with_limit.log"""
import multiprocessing, os, sys
sys.dont_write_bytecode = True
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; F = R / "experiments/review_paper_2026-12-27/from_the_paper.py"
OLD = "b = ((s[j, ax] * sg[j] - L) / (s[j, 2 + ax] * sg[j]))[:, None];"; NEW = "b = np.minimum((s[j, ax] * sg[j] - L) / (s[j, 2 + ax] * sg[j]), np.broadcast_to(dt, len(s))[j])[:, None];"


def errors(job):
    """Error of every hit of one event with the text of section 4 and the limit."""
    year, law = job; s = F.read_text(); assert s.count(OLD) == 1; s = s.replace(OLD, NEW); i = s.index("        e = errors(H,"); s = s[:i] + "        E.append(errors(H, {**dict(beta=0.0), **th}))\n"
    sys.argv = [str(F), f"year={year}"] + ["law=rolling"] * (law == "rolling"); E = []; exec(compile(s, str(F), "exec"), {"__name__": "__main__", "__file__": str(F), "E": E}); return E[0]


if __name__ == "__main__":
    jobs = [(y, l) for y in ("2026", "2025") for l in ("slip", "rolling")]; z = np.load(R / "outputs/crossing_time/main.npz"); worst = {"limited": 0.0, "original": 0.0}; hits = 0
    with multiprocessing.get_context("fork").Pool(2) as pool: E = pool.map(errors, jobs, chunksize=1)
    print("text of section 4 with the limit against the programs, error 0.5 s ahead of every real hit")
    for (y, law), e in zip(jobs, E):
        for v, name in (("limited", "corrected"), ("original", "tested")):
            a = z[f"{y}|{'ours' if law == 'slip' else 'rolling'}|{v}"][:, 1]; d = np.abs(a - e); assert (np.isnan(e) == np.isnan(a)).all(); worst[v] = max(worst[v], np.nanmax(d))
            print(f"{y} {law:7s} filter, text {np.nanmean(e):6.2f} mm, {name:9s} programs {np.nanmean(a):6.2f} mm; per hit: median {np.nanmedian(d):.4f}, largest {np.nanmax(d):7.3f} mm; more than 0.03 mm at {(d > .03).sum()} of {len(e)} hits")
        hits += len(e) * (law == "slip")
    print(f"ALL {hits} HITS, both filters: largest difference to the corrected programs {worst['limited']:.3f} mm, to the tested programs {worst['original']:.1f} mm")
