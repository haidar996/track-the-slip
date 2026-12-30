"""Writes the single results of the second catching test (locked, evaluated once on 2026-12-27) into one small table, so that its result can be calculated again without the 1.3 GB of raw runs.
Nothing is simulated or evaluated again; only stored results are copied.  One line = one run of a counted launch (sets 1 to 7; set 0 was the rehearsal on development launches).
Columns: method, set, launch, draw of the camera noise, lifted at all (1/0), closings of the hand until then, speed of the ball at the first closing (m/s, empty: the hand never closed), time of the grasp (s, empty: none).
Usage: catch_table.py"""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "outputs/catch_mppi_2"; rows = []
for j in range(1, 8):
    keep = set(json.loads((R / f"set{j}/count.json").read_text()))
    for f in sorted((R / f"set{j}/runs").glob("*.json")):
        d = json.loads(f.read_text()); rows += [(d["method"], j, r["id"], d["draw"], int(bool(r["success"])), r["attempts"], *("" if r[k] is None else repr(round(r[k], 6)) for k in ("speed_first", "t_grasp"))) for r in d["results"] if r["id"] in keep]
assert len(rows) == len({r[:4] for r in rows}) == 451 * 3 * 3, len(rows)
(R / "single_runs.csv").write_text("method,set,launch,draw,lifted,closings,speed_first,t_grasp\n" + "".join(",".join(map(str, r)) + "\n" for r in sorted(rows))); print(f"{len(rows)} runs written, {(R / 'single_runs.csv').stat().st_size / 1e3:.0f} kB")
