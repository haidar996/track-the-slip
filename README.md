# Track the slip

Code, learned constants, locked rules and results of the paper

> Haidar Saad and Alaa Hussein, *Track the slip: what a robot must know to forecast a rolling ball after a wall bounce*,
> Manara University, Lattakia, Syria. Manuscript, 2026.

A ball that rolls to a wall still has its old spin after the bounce. It slides, slows down and rolls again. A camera sees
only positions. The paper compares ways to forecast this motion: filters that ignore the slide, filters that let the ball
slide by a wrong, a learned or a calculated amount, a curve fit, and neural networks. The calculated slip is our filter: a
rolling ball has only one possible horizontal spin, so the filter knows the spin before the bounce and carries it through
the bounce with a friction law.

| Mean error 0.5 s ahead | Rolling filter | Slip filter (ours) |
|---|---|---|
| Simulation (MuJoCo, realistic camera), locked test | 73.7 mm | **54.7 mm** |
| Real golf balls, RoboCup 2026, 242 wall hits, locked test | 84.1 mm | **74.7 mm** |
| Real golf balls, RoboCup 2025, 281 wall hits, locked test | 94.0 mm | **65.3 mm** |

## What counts is the slip right after the bounce

The same real hits, five filters that learned on the same hits (mean error 0.5 s ahead). Under locked rules only the rolling
filter, the slip filter and an IMM were compared; the other rows are analyses after the tests.

| Filter | Slip away from the wall right after the bounce | 2026 | 2025 |
|---|---|---|---|
| Rolling | none | 84.1 mm | 94.0 mm |
| IMM | the ball slides, but the amount is not known | 82.7 mm | 90.9 mm |
| Forgets the spin | 1 times the new speed (and as much along the wall) | 81.5 mm | 87.5 mm |
| Constant slip, learned | 1.43 (2026) and 1.88 times (2025) | 75.5 mm | 64.9 mm |
| Slip filter (ours) | calculated; 1.49 and 1.75 times for a head-on hit | 74.7 mm | 65.3 mm |

If the slip is fixed at 12 values and all other constants are learned again, too little and too much slip are both worse. The
error is lowest at about 1.5 times the new speed in 2026 and at 2 times in 2025 (`docs/slip_sweep_results.md`).

## What the results do not show

- **The real balls do not show that a filter needs the memory of the spin.** They all rolled before the wall, and there a
  learned constant slip is as accurate. In simulation the memory helps. A locked test with 500 new launches confirmed this:
  51.8 mm with the memory, 59.5 mm with the constant slip (difference -7.7 mm, 95 % interval -9.7 to -6.1, better in 370 of
  486 launches). About half of the difference comes from balls that meet a second wall before they roll again. The rules of
  this test were uploaded before the launches could exist: `docs/constant_slip_test_design.md`,
  `docs/constant_slip_test_results.md`, `LOCKS.md`.
- **Right after a bounce, a curve fit is more accurate.** The software of the RoboCup team TIGERs Mannheim fits a sliding and
  rolling path to the positions after a contact with a robot. We moved this idea to walls. From the fifth image after the hit
  on, and if the time of the hit is known, its error is 54.5 against 65.5 mm (2026) and 38.3 against 48.9 mm (2025). It
  cannot forecast earlier or across a second wall. The filter followed by the fit is better than the filter alone (72.8 and
  62.5 mm over all forecasts, calculated after the result was known). This comparison is an analysis after the tests:
  `docs/path_fit_and_wall_place_design.md`, `docs/path_fit_and_wall_place_results.md`.
- **With several hundred real hits to learn from, a neural network is as good or better** (68.0 mm in 2026, 64.2 mm in
  2025). The smallest errors come from the same network on top of the slip filter (65.3 and 61.7 mm).
- The filter does not help if balls slide before the first bounce, it is worse than the rolling filter where balls never
  slide, and constants learned in simulation do not transfer to real balls.

The paper reports these and the other limits.

## A small error in the filter programs

The slip filter, the rolling filter, the IMM and all their variants contain an error. We found it on 30 December 2026, after
all tests. A measurement can put the estimate behind a wall while the ball hardly moves towards this wall. The program then
calculates a time since the impact of seconds instead of milliseconds and shifts the ball along the wall, in rare cases by
metres. The programs here stay as they were tested, and the paper reports their numbers.

**If you want to use the filter, apply the correction (one line):**

```bash
patch -p1 < docs/impact_time.patch
```

It also corrects the IMM filter, which uses the same file. The copies of `slipkf_core.cpp` under `experiments/` contain the
same line.

We repeated the tests with corrected programs, first with the same constants and then with constants learned again. The mean
errors 0.5 s ahead change by at most 0.5 mm in the first case and 0.7 mm in the second, and none of 33 comparisons changes its
answer. The two catching tests and the networks on top of a filter were not repeated. Details:
`docs/known_error_impact_time.md`, `docs/corrected_programs_results.md`.

## Where things are

| Path | Content |
|---|---|
| `slipkf.py`, `slipkf_core.cpp` | the slip filter and the rolling filter |
| `immkf.py`, `immkf_core.cpp` | the IMM filter |
| `estimators/` | KalmanNet and older filters |
| `arena_sim.py`, `sim_c.py`, `sensing/`, `scenes/`, `dataset.py` | simulators and camera |
| `experiments/step_*.py` | learning, final test and analyses in simulation |
| `experiments/real_ball/`, `experiments/real_ball_2025/` | reading the logs, learning, tests and networks on real balls |
| `experiments/limits_2026-12-25/` | extended filter and the test on sliding balls |
| `experiments/review_2026-12-25/`, `_12-26/`, `_12-27/` | analyses after the tests: filters that forget the spin or use a constant slip, hops, uncertainty, worse camera, other kinds of filters |
| `experiments/review_paper_2026-12-27/` | checks of the paper: both filters written again from its text alone (`from_the_paper.py`), hits that the selection leaves out, learned inertia, GRU for one camera |
| `experiments/review_6_2026-12-28/` | review of all results: headline numbers calculated again with other programs, time of the gain, angle of the hit, clock of the camera |
| `experiments/constant_slip_test/` | locked test in simulation: memory of the spin against a learned constant slip |
| `experiments/review_7_2026-12-29/` | comparison with the closest idea (path fit) and with a learned uncertainty for the place of the wall; a second program that checks it |
| `experiments/all_methods_2026-12-29/` | all methods side by side on the same real hits |
| `experiments/slip_sweep_2026-12-29/` | filter with the slip fixed at 12 values |
| `experiments/crossing_time_2026-12-30/`, `experiments/corrected_programs_2026-12-30/` | the known error in the filter programs, and all comparisons again with corrected programs |
| `experiments/review_8_2026-12-30/` | headline numbers calculated again from the stored errors (`headline_numbers.py`, runs from this repository alone); do golf balls slide like solid balls after a wall (`floor_factor.py`), and the league's calibration for kicked balls (`league_calibration.py`): these two need the wall hits that the programs read from the match logs |
| `experiments/corner_balls/` | rules and program for reading further public matches, to test the spin memory on balls that meet two walls (not run yet) |
| `experiments/planner_2026-12-25/`, `experiments/catch_2/` | the two catching tests |
| `docs/` | rules, amendments, checksums and results of the tests; results on the development launches (`step4` to `step6`) |
| `LOCKS.md` | when the rules were locked |
| `outputs/`, `logs/` | learned constants, errors of every launch or hit, printed results |
| `paper/` | programs that make the tables and figures and check the numbers in the text |

## Setup

Python 3.10 and `g++`. The versions that we used are in `docs/protocol_v2_versions.json`. The C++ parts are compiled
when they are first used.

```bash
python3 example.py      # a ball rolls to a wall and back; the filter forecasts it
```

## What is not here

- **The match logs and parts of them.** The logs of the RoboCup Small Size League are public at
  <https://ssl.robocup.org/game-logs/>. We do not distribute them. The files we used are listed, with
  checksums for the files of the locked tests, in `docs/real_ball_match_files.csv`. The programs that read the wall hits are included.
- **The planner of the catching tests.** It belongs to our other paper, *Grasping Moving Objects with One Fixed
  Camera: A Preregistered Simulation Study of Self-Occlusion* (A. Hussein and H. Saad).
- **The weights of most networks for real balls.** We stored only their errors (`outputs/real_ball_2025/net_fair/`); the
  program that learns them is `experiments/real_ball_2025/net_fair.py`.
- **The meshes of the robot arm** and the compiled libraries.
- **The simulated launches.** The programs make them again.
- **The manuscript.** `paper/check_numbers.py` needs it and therefore does not run from this repository alone.
  `paper/make_tables.py` and four of the seven figures of `paper/make_figures.py` do (`tests`, `amount`, `hops`, `factors`);
  the figures `idea`, `matches` and `when` also need the motion of single hits.
- **Internal notes.** Some programs and documents name notes of our working repository that are not copied here.

Locked programs are unchanged, so that their checksums still hold. Some of them contain absolute paths of our computer.

## Authors

- **Haidar Saad**: method, software (filter, simulators, evaluation), tests, analysis, writing
- **Alaa Hussein**: software (planner), review and editing

## License

MIT, see `LICENSE`.
