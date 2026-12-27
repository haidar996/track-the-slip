"""Count the pilot results: count.py FILE.json ..."""
import sys, json
import numpy as np
for p in sys.argv[1:]:
    q = json.load(open(p)); r = q["results"]; ok = [x for x in r if x["success"]]; mv = [x for x in ok if x["speed_grasp"] >= .1]; f = lambda k, s: "-" if not s else f"{np.median([x[k] for x in s]):.2f}"
    print(f"{q['method']:14s} {q['mode']:5s} {len(r):3d} launches: lifted {len(ok):2d}, out of the motion (at least 0.1 m/s) {len(mv):2d} = {100 * len(mv) / len(r):.0f} %; ball speed median {f('speed_grasp', mv)} m/s, largest {max([x['speed_grasp'] for x in mv], default=0):.2f}; time {f('t_grasp', mv)} s; all attempts: blind {f('blind', [x for x in r if x.get('blind') is not None])} s, true offset between ball and hand at the closing {f('offset_mm', [x for x in r if x.get('offset_mm') is not None])} mm; no attempt {sum(x['attempts'] == 0 for x in r)}; {np.mean([x['seconds'] for x in r]):.0f} s per launch" + (f"; errors {sum(bool(x['error']) for x in r)}" if any(x["error"] for x in r) else ""))
if len(sys.argv) > 2:
    R = [{x["id"]: x["success"] and x["speed_grasp"] >= .1 for x in json.load(open(p))["results"]} for p in sys.argv[1:]]; both = set.intersection(*map(set, R)); print("on the", len(both), "launches in all files:", [sum(a[i] for i in both) for a in R])
