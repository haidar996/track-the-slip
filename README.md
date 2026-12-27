# Track the slip

Code, learned constants, locked rules and results of the paper

> Haidar Saad and Alaa Hussein, *Track the slip: spin memory in a Kalman filter improves the forecast of rolling balls
> after wall bounces*, Manara University, Lattakia, Syria. Manuscript, 2026.

A rolling ball has only one possible horizontal spin. The filter uses this fact, carries the spin through a wall bounce
and predicts how the ball slides afterwards. It needs positions only.

| Mean error 0.5 s ahead | Rolling filter | Slip filter |
|---|---|---|
| Simulation (MuJoCo, realistic camera) | 73.7 mm | **54.7 mm** |
| Real golf balls, RoboCup 2026, 242 wall hits | 84.1 mm | **74.7 mm** |
| Real golf balls, RoboCup 2025, 281 wall hits | 94.0 mm | **65.3 mm** |

The filter is worse than the rolling filter where balls never slide, and constants learned in simulation do not transfer
to real balls. The paper reports these and the other limits.

## Where things are

| Path | Content |
|---|---|
| `slipkf.py`, `slipkf_core.cpp` | the slip filter and the rolling filter |
| `immkf.py`, `immkf_core.cpp` | the IMM filter |
| `estimators/` | KalmanNet and older filters |
| `arena_sim.py`, `sim_c.py`, `sensing/`, `scenes/`, `dataset.py` | simulators and camera |
| `experiments/step_*.py` | learning, final test and analyses in simulation |
| `experiments/real_ball/`, `experiments/real_ball_2025/` | reading the logs, learning and tests on real balls |
| `experiments/limits_2026-12-25/` | extended filter and the test on sliding balls |
| `experiments/planner_2026-12-25/`, `experiments/catch_2/` | the two catching tests |
| `docs/` | rules, amendments, checksums and results of the tests |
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
- **The meshes of the robot arm** and the compiled libraries.
- **The simulated launches.** The programs make them again.
- **The manuscript.** `paper/check_numbers.py` needs it and therefore does not run from this repository alone.

Locked programs are unchanged, so that their checksums still hold. Some of them contain absolute paths of our computer.

## Authors

- **Haidar Saad**: method, software (filter, simulators, evaluation), tests, analysis, writing
- **Alaa Hussein**: software (planner), review and editing

## License

MIT, see `LICENSE`.
