# Programs of the second committee review (2026-12-25)

They only read the results of the project and write nothing outside this folder. Run them from `ball_estimation/`, with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -W ignore -B`.
Results: `docs/committee_review_2_2026-12-25.md`, `docs/real_ball_test_results_2026-12-25.md` and `docs/spin_memory_and_uncertainty_2026-12-25.md`. None of these checks is part of the locked rules.

| Program | Question |
|---|---|
| `second_new.py outputs/real_ball_test` | Statistics of the real-ball test with an independent program |
| `by_match.py outputs/real_ball_test` | The same tests with whole matches as the unit |
| `why_out.py outputs/real_ball_test` | Which rule removes how many hits? |
| `sliding_hits.py outputs/real_ball_test FOLDER new` | Filters on hits that were left out because the ball did not roll freely |
| `spinmem/run.py check`, `real forget`, `real free`, `sim forget`, `sim free`; then `spinmem/stats.py` | Does the filter need the memory of the spin? How much spin survives a bounce? |
| `spinmem/cams.py learn forget\|free CAMERA`, then `spinmem/cams.py table` | The same for all 5 cameras, 3 starts, simulators B, C, D (rules at the top of the program, written before the runs) |
| `spinmem/no_wall_friction.py CAMERA` | Does the limit of the wall friction hold back the filter that forgets the spin? |
| `spinmem/real_r_starts.py 0\|1\|2`, then `table` | Learned share of the spin on the 90 learning hits, all three starts |
| `nis_all.py FILTER CAMERA`, then `nis_all.py table` | Honest uncertainty for 3 filters and 5 cameras |
| `nis.py slip+mu all_real` | Is the uncertainty of the filter honest? One common noise factor |
| `true_noise.py slip+mu` | Both filters with the true shape of the camera noise (`trueR/` = changed copy of the filter) |
| `wide_limits.py imm`, `real_limits.py roll+mu 0 2`, `beta_check.py` | Do the limits of the learned numbers hold a filter back? |
| `stick.py real_new`, `stick.py C` | Does a filter stick to the wall? |
| `wall_place.py` | Where do the real balls turn, compared with the wall in the filter? |
| `online_gap.py`, `hit211b.py` | The one value that differs from the online filter |
| `tracker.py new` | Tracking program of a RoboCup team as the source of position and speed |
| `own_score.py PART OF` | Main result of the simulation from the raw recordings |
| `immx/test.py C all_real` | Exact IMM forecast. First: `g++ -O3 -march=native -std=c++17 -I. -shared -fPIC -o experiments/review_2026-12-25/immx/mc.so experiments/review_2026-12-25/immx/mc.cpp` |
| `doc_check.py`, `leaks.py` | Numbers of the result document; do learning and test data mix? |

After the move into this folder I ran `second_new.py`, `by_match.py`, `why_out.py`, `spinmem/run.py check` and `spinmem/stats.py` again: same results. In the others only the paths were changed.
`true_noise.py` and `spinmem/run.py` compile their copy of the filter on first use.
