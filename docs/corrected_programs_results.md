# Results: the locked launches and the learning again, with corrected programs (2026-12-30)

Rules: `corrected_programs_design.md` (written before the first run, checksum `8196bebde95b21dc` in all logs). Program: `experiments/corrected_programs_2026-12-30/corrected.py`. Logs: `logs/corrected_*.log`. Results: `outputs/corrected_programs/result.json`.

This is an analysis on known data. The locked tests stay as they were evaluated.

## Answer
- **Added on 2027-01-01:** all twelve methods side by side with corrected programs, the twin of the table in the paper: `experiments/corrected_programs_2026-12-30/all_methods_corrected.py` -> `outputs/corrected_programs/all_methods.json`. No difference to the rolling filter changes its answer.
- **33 comparisons, repeated 58 times with corrected programs (once with the published constants, 25 of them also with constants learned again): no answer changes.**
- Corrected programs, published constants: the 330 means of the final test (11 filters, 6 pairs of simulators, 5 cameras) change by at most 0.14 mm, the 25 means of the constant-slip test by at most 0.08 mm, the means on the real balls by at most 0.5 mm.
- Constants learned again: the means change by at most 0.7 mm (real balls: at most 0.64 mm, IMM 2026; simulation: at most 0.66 mm, constant slip on B).
- The slip sweep keeps its valley at both events (both reading rules are met). Two details move: see below.

## Checks before the numbers count
- The original programs, called by the same script, repeat the stored errors (final test 5e-07 mm, all others 0 or below 1e-6 mm).
- Learning with the original programs, called by the same script, gives the published constants exactly (16 runs, relative difference 0.0).

## Mean errors, 0.5 s ahead, mm (tested / corrected / learned again)

| Filter | Real balls 2026 | Real balls 2025 | Constant-slip test, C | Final test, C | Final test, B | Final test, D |
|---|---|---|---|---|---|---|
| rolling | 84.1 / 83.6 / 83.6 | 94.0 / 93.9 / 93.9 | 70.7 / 70.8 / 70.8 | 73.7 / 73.7 / 73.8 | 62.5 / 62.5 / 62.6 | 56.1 / 56.2 / 56.2 |
| IMM | 82.7 / 82.4 / 82.0 | 90.9 / 90.7 / 90.4 | 68.7 / 68.7 / 68.4 | 71.2 / 71.2 / 71.0 | 60.3 / 60.3 / 60.3 | 53.9 / 53.9 / 53.7 |
| forgets | 81.5 / 81.4 / 81.3 | 87.5 / 87.3 / 86.9 | 59.6 / 59.7 / 59.3 | 62.2 / 62.3 / 61.9 | 56.1 / 56.0 / 55.8 | 50.3 / 50.3 / 50.2 |
| constant slip | 75.5 / 75.2 / 75.2 | 64.9 / 64.5 / 64.5 | 59.5 / 59.6 / 60.0 | 61.8 / 61.8 / 62.4 | 50.9 / 50.8 / 51.5 | 48.4 / 48.4 / 48.7 |
| ours | 74.7 / 74.7 / 74.7 | 65.3 / 65.2 / 65.2 | 51.8 / 51.8 / 51.9 | 54.7 / 54.7 / 54.8 | 46.9 / 46.8 / 47.1 | 47.9 / 47.9 / 48.0 |
| extended | 71.8 / 72.2 / 72.1 | 63.0 / 62.9 / 63.0 | - | - | - | - |

Simulation: realistic camera.

## All comparisons (difference in mm, 95 % interval, answer by the rule of the paper)

| Comparison | Tested | Corrected programs | Learned again |
|---|---|---|---|
| 2026: imm - rolling | -1.4 [-1.8, -1.0] better | -1.2 [-1.7, -0.5] better | -1.6 [-2.0, -1.1] better |
| 2026: forgets - rolling | -2.6 [-4.2, -0.8] better | -2.2 [-4.0, -0.4] better | -2.3 [-3.8, -0.5] better |
| 2026: constant - rolling | -8.5 [-11.3, -5.9] better | -8.5 [-11.3, -5.8] better | -8.4 [-11.2, -5.8] better |
| 2026: ours - rolling | -9.4 [-11.9, -6.7] better | -9.0 [-11.2, -6.6] better | -8.9 [-11.1, -6.5] better |
| 2026: extended - rolling | -12.3 [-14.5, -10.1] better | -11.4 [-14.0, -9.2] better | -11.6 [-14.0, -9.4] better |
| 2026: ours - imm | -8.0 [-10.4, -5.4] better | -7.8 [-10.0, -5.3] better | -7.3 [-9.5, -4.9] better |
| 2026: ours - forgets | -6.8 [-8.5, -4.9] better | -6.8 [-8.4, -4.8] better | -6.6 [-8.5, -4.3] better |
| 2026: ours - constant | -0.9 [-3.2, +1.0] no clear difference | -0.5 [-2.2, +1.0] no clear difference | -0.5 [-2.3, +1.0] no clear difference |
| 2026: after the hit, path fit - ours | -10.9 [-15.0, -6.7] better | -11.0 [-15.4, -6.6] better | -10.8 [-15.2, -6.4] better |
| 2025: imm - rolling | -3.2 [-6.4, -0.1] better | -3.2 [-6.5, -0.1] better | -3.4 [-6.6, -0.5] better |
| 2025: forgets - rolling | -6.6 [-9.9, -3.6] better | -6.6 [-9.9, -3.6] better | -7.0 [-10.0, -4.2] better |
| 2025: constant - rolling | -29.2 [-35.0, -23.4] better | -29.4 [-35.0, -23.8] better | -29.4 [-35.1, -23.7] better |
| 2025: ours - rolling | -28.8 [-34.1, -23.8] better | -28.7 [-34.1, -23.5] better | -28.7 [-34.1, -23.6] better |
| 2025: extended - rolling | -31.1 [-36.9, -25.5] better | -30.9 [-36.8, -25.3] better | -30.9 [-36.8, -25.3] better |
| 2025: ours - imm | -25.6 [-30.5, -21.0] better | -25.5 [-30.4, -20.9] better | -25.2 [-29.9, -20.7] better |
| 2025: ours - forgets | -22.2 [-25.2, -19.0] better | -22.1 [-25.1, -18.7] better | -21.7 [-24.8, -18.5] better |
| 2025: ours - constant | +0.4 [-0.9, +1.5] no clear difference | +0.7 [-0.2, +1.6] no clear difference | +0.7 [-0.2, +1.6] no clear difference |
| 2025: after the hit, path fit - ours | -10.6 [-12.9, -8.2] better | -10.6 [-12.9, -8.1] better | -10.6 [-12.9, -8.2] better |
| final test, C, realistic camera: ours - rolling (primary) | -19.0 [-20.9, -17.0] better | -19.0 [-21.0, -17.1] better | -19.0 [-21.0, -17.1] better |
| final test, C, ideal: ours - rolling | -13.5 [-15.3, -11.7] better | -13.5 [-15.4, -11.8] better | - |
| final test, C, noise: ours - rolling | -14.9 [-16.4, -13.4] better | -15.0 [-16.5, -13.4] better | - |
| final test, C, all_plane: ours - rolling | -14.8 [-16.6, -12.9] better | -14.9 [-16.7, -13.0] better | - |
| final test, C, dropout_silent_noisy: ours - rolling | -8.7 [-11.4, -5.5] better | -8.7 [-11.4, -5.5] better | - |
| final test, C, all_real, against KalmanNet: ours - KalmanNet | -21.2 [-24.0, -18.3] better | -21.1 [-23.9, -18.3] better | -21.0 [-23.9, -18.2] better |
| final test, B, all_real: ours - rolling | -15.6 [-17.6, -13.7] better | -15.7 [-17.7, -13.8] better | -15.5 [-17.7, -13.2] better |
| final test, D, all_real: ours - rolling | -8.2 [-9.5, -6.8] better | -8.3 [-9.6, -6.9] better | -8.2 [-9.6, -6.8] better |
| constant-slip test, C, realistic camera: ours - constant (primary) | -7.7 [-9.7, -6.1] better | -7.7 [-9.8, -6.1] better | -8.2 [-10.2, -6.5] better |
| constant-slip test, ideal, against the constant slip | -5.0 [-6.0, -4.0] better | -5.0 [-6.0, -4.0] better | - |
| constant-slip test, noise, against the constant slip | -5.7 [-6.8, -4.7] better | -5.7 [-6.8, -4.7] better | - |
| constant-slip test, all_plane, against the constant slip | -6.8 [-8.6, -5.3] better | -6.8 [-8.7, -5.3] better | - |
| constant-slip test, dropout_silent_noisy, against the constant slip | -6.5 [-8.8, -4.6] better | -6.5 [-8.9, -4.6] better | - |
| constant-slip test, all_real, against the filter that forgets the spin | -7.8 [-9.3, -6.4] better | -7.9 [-9.3, -6.4] better | -7.5 [-8.9, -6.0] better |
| constant-slip test, all_real, only forecasts for which the ball slid at a later bounce, against the constant slip | -28.4 [-39.7, -19.6] better | -28.6 [-39.9, -19.7] better | -27.7 [-38.5, -19.1] better |

## The slip fixed at 12 values (all forecasts, mm)

| Slip | 2026 tested | 2026 corrected | 2026 learned again | 2025 tested | 2025 corrected | 2025 learned again |
|---|---|---|---|---|---|---|
| 0.00 | 83.3 | 80.3 | 80.3 | 92.5 | 92.4 | 92.6 |
| 0.25 | 80.2 | 79.9 | 80.3 | 89.4 | 89.3 | 88.9 |
| 0.50 | 80.8 | 79.7 | 80.3 | 84.7 | 84.6 | 84.5 |
| 0.75 | 79.0 | 78.5 | 78.6 | 80.9 | 80.7 | 80.9 |
| 1.00 | 82.6 | 76.9 | 76.7 | 76.9 | 76.8 | 77.2 |
| 1.25 | 75.8 | 75.4 | 75.1 | 73.3 | 73.2 | 73.3 |
| 1.50 | 75.3 | 75.1 | 75.8 | 68.6 | 68.4 | 68.6 |
| 1.75 | 76.3 | 76.0 | 75.9 | 65.6 | 65.4 | 65.3 |
| 2.00 | 78.5 | 78.2 | 78.2 | 64.9 | 64.7 | 64.7 |
| 2.25 | 83.4 | 82.4 | 82.4 | 66.9 | 66.7 | 66.9 |
| 2.50 | 87.8 | 85.8 | 86.8 | 72.0 | 71.7 | 71.7 |
| 3.00 | 88.3 | 86.4 | 87.9 | 97.3 | 97.1 | 82.9 |

- 2026: the lowest point moves from 1.50 (95 % interval 1.25 to 1.50) to 1.25 (1.25 to 1.75). The valley is flat there: between 1.00 and 1.75 the error changes by less than 2 mm.
- 2025: the lowest point stays at 2.00 (1.75 to 2.00).
- 2025, slip 3.00: the error falls from 97.3 to 82.9 mm. With this wrong slip the three starts of the learning end in different places (learning errors before 88.8 / 91.6 / 96.3, now 96.0 / 95.0 / 94.2 mm). The value there is therefore uncertain by about 15 mm; it stays 18.2 mm [13.0, 23.5] above the lowest point.

## How to read "learned again"
Differences between the published constants and the constants learned again do not come from the correction alone. A change in the rounding of the program is enough to send the learning to another place (example: our filter for 2025 has a learning error of 70.6 mm with the program that made its published constants and 69.4 mm with another program that calculates the same).

## Not part of this run
- **The two catching tests.** Their arm used filters with the error. Repeating the second one takes about 6 hours (first run: 00:25 to 06:32). A shorter way: only launches in which the forecast changes have to be run again. Not done.
- **The networks that stand on a filter.** They would have to learn again with corrected filters. Not done.
- KalmanNet, the GRU, the path fit and the estimators for the planner do not contain the error.
