"""The IMM, the strongest classical opponent of the main test, learns on the same 90 real wall hits as our filters (docs/real_ball_test_amendment_1.md).
Same learning program and settings as in real_learn.py: 200 steps, 3 starts, all learning hits in one batch; every match is forecast only with numbers that were learned WITHOUT it.
  python3 -W ignore -B real_learn_imm.py learn PART OF        parts can run at the same time; finished files are skipped
  python3 -W ignore -B real_learn_imm.py result               both IMMs and our filters on the old matches"""
import sys, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_learn as R                                                                            # data, folds and settings of our filters
import immkf as I, step_11a_learn_opponents                                                       # this import switches the learning program (step_10b_learn) from our filters to the IMM
OUT, FILTERS = R.FOLDER / "learned_imm", ("imm", "imm+mu")


def learn(part, of, minutes=90):
    H = R.load_hits(); D = R.build(H, (0.5,))[0]; FO = R.folds(H); t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); assert R.S10.K is I and len(H) == 90
    for f, i, j in [(f, i, j) for j in range(3) for i in FO for f in FILTERS][int(part)::int(of)]:
        out = OUT / f"{f}_fold{i}_s{j}.json"; low = open("/sys/class/power_supply/AC/online").read().strip() != "1" and int(open("/sys/class/power_supply/BAT0/capacity").read()) < 30
        if out.exists(): continue
        if low or time.time() - t0 > 60 * float(minutes): print("stopped:", "battery" if low else "time limit"); return
        tr = np.setdiff1d(np.arange(len(H)), FO[i]); R.S10.BATCH = len(tr); t = time.time(); v, on, r = R.S10.learn(D, tr, tr, f, j, 200, 0.08, 1); th = I.to_params(v, on); tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(filter=f, fold=i, start=j, n_train=len(tr), left_out=FO[i].tolist(), train_error=r["train_error"], first_error=r["val"][0][1], skipped=r["skipped_steps"], at_bound=r["at_bound"], numbers={k: float(th[k]) for k, o in zip(I.NAMES, on) if o}, seconds=time.time() - t))); tmp.rename(out)
        print(f"{f:7s} without match {i:3s} start {j}: learning error {1000 * r['val'][0][1]:.1f} -> {1000 * r['train_error']:.1f} mm, skipped {r['skipped_steps']}, at bound {r['at_bound']}, {time.time() - t:.0f} s", flush=True)
    print(f"END part {part} of {of}, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
