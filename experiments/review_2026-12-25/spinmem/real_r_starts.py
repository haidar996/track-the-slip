"""How much spin survives a bounce of the REAL balls?  Learns r (and all other numbers) on the 90 hits of matches 1 to 9, one start per call; the new test hits are not read.
Same learning as run.py real free; only a stored record of all three starts.   Usage (from ball_estimation/):  real_r_starts.py 0|1|2     then     real_r_starts.py table"""
import sys, json, time
import numpy as np
from pathlib import Path
S = "experiments/review_2026-12-25/spinmem"; sys.path.insert(0, S); import slipkf as K; assert "spinmem" in K.__file__
A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = ["experiments/real_ball", "experiments", "."]
if A[0] == "table":
    R = [json.loads(Path(f"{S}/numbers/real_free_s{j}.json").read_text()) for j in range(3)]; b = min(R, key=lambda r: r["train_error"]); q = json.loads(Path(f"{S}/real_free.json").read_text())
    print("real balls, learned share of the spin:", ", ".join(f"start {r['start']}: r = {r['numbers']['c_t']:.3f} ({1000 * r['train_error']:.2f} mm)" for r in R)); print("best start equals the stored numbers of run.py, largest difference:", max(abs(b["numbers"][k] - q[k]) for k in q))
    sys.exit()
K.SPEC["c_t"] = (0, .5, -.3, 1.5, "all")
import step_10b_learn as L; import real_test as T, real_data as RD
j, t = int(A[0]), time.time(); H = RD.load_hits(T.OLD); D = RD.build(H, (0.5,))[0]; tr = np.arange(len(H)); assert len(H) == 90; L.GEO = RD.GEO; L.BATCH = len(tr)
v, on, r = L.learn(D, tr, tr, "slip+mu", j, 200, 0.08, 1); th = K.to_params(v, on)
Path(f"{S}/numbers/real_free_s{j}.json").write_text(json.dumps(dict(what="free", cond="real, 90 hits of matches 1 to 9", start=j, steps=200, train_error=r["train_error"], at_bound=r["at_bound"], skipped=r["skipped_steps"], seconds=round(time.time() - t), numbers={k: float(x) for k, x in th.items()})))
print(f"real free start {j}: learning error {1000 * r['train_error']:.2f} mm, r = {th['c_t']:.3f}, at a limit {r['at_bound']}, skipped {r['skipped_steps']} ({time.time() - t:.0f} s)", flush=True)
