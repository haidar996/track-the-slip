# Slip fixed at 12 values: results (2026-12-30, analysis after the tests)

Rules: `slip_sweep_design.md` (reading rules were added before the first learning run had finished). Program: `experiments/slip_sweep_2026-12-29/sweep.py`. Logs: `logs/slip_sweep_learn.log` (72 learning runs, 15 minutes), `logs/slip_sweep_test.log`. Evaluated once, all values together.

**Both rules are met at both events.** The error 0.5 s ahead has a valley, and the valley lies near the slip in the images.

| Slip away from the wall (times the new speed) | 2026 learning error | 2026 test error | minus learned constant | 2025 learning error | 2025 test error | minus learned constant |
|---|---|---|---|---|---|---|
| 0.00 | 67.5 | 83.3 | +7.8 [+3.4, +12.9] | 96.0 | 92.5 | +27.7 [+21.9, +33.4] |
| 0.25 | 67.2 | 80.2 | +4.7 [+1.6, +8.0] | 92.1 | 89.4 | +24.5 [+19.3, +29.4] |
| 0.50 | 66.7 | 80.8 | +5.2 [+3.0, +7.7] | 87.4 | 84.7 | +19.8 [+14.8, +24.8] |
| 0.75 | 63.3 | 79.0 | +3.5 [+1.7, +5.3] | 84.1 | 80.9 | +16.0 [+11.5, +20.5] |
| 1.00 | 61.7 | 82.6 | +7.1 [+0.7, +21.2] | 80.1 | 76.9 | +12.1 [+8.1, +16.1] |
| 1.25 | 60.7 | 75.8 | +0.2 [-0.5, +0.9] | 77.0 | 73.3 | +8.4 [+5.5, +11.2] |
| 1.50 | 60.2 | 75.3 | -0.2 [-0.6, +0.2] | 73.6 | 68.6 | +3.8 [+1.8, +5.8] |
| 1.75 | 61.1 | 76.3 | +0.7 [-0.0, +1.4] | 71.7 | 65.6 | +0.7 [-0.6, +1.8] |
| 2.00 | 63.8 | 78.5 | +3.0 [+1.9, +4.0] | 71.3 | 64.9 | +0.1 [-0.9, +0.9] |
| 2.25 | 67.3 | 83.4 | +7.9 [+6.2, +9.8] | 74.9 | 66.9 | +2.0 [+0.5, +3.6] |
| 2.50 | 74.5 | 87.8 | +12.2 [+8.5, +15.6] | 81.3 | 72.0 | +7.1 [+4.6, +9.5] |
| 3.00 | 75.4 | 88.3 | +12.8 [+9.4, +16.1] | 88.8 | 97.3 | +32.4 [+26.0, +39.2] |

| | 2026 | 2025 |
|---|---|---|
| Lowest point, 95 % interval | 1.50 [1.25, 1.5] | 2.00 [1.75, 2.0] |
| Lowest minus slip 0 | -8.0 [-13.3, -3.5] | -27.6 [-33.6, -21.8] |
| Lowest minus slip 1.00 | -7.3 [-21.5, -0.9] | -12.0 [-16.2, -8.0] |
| Lowest minus slip 3.00 | -13.0 [-16.5, -9.5] | -32.3 [-39.7, -25.6] |
| Slip in the images, median [middle half] | 1.30 [1.11, 1.45] | 1.68 [1.36, 1.99] |
| Not clearly worse than the learned constant | 1.25, 1.50, 1.75 | 1.75, 2.00 |
| After the hit: lowest point | 1.50 [1.25, 1.5] | 2.00 [1.75, 2.0] |

## What to say, and what not
- The other 17 constants were learned again for every value, and they cannot make up for a wrong slip.
- The value 82.6 mm at 1.00 in 2026 comes from one forecast (5.7 m), caused by the program error of `known_error_impact_time.md`. With corrected programs it is 76.9 mm, and both rules are still met.
- In 2026 the valley is flat: with corrected programs the error changes by less than 2 mm between 1.00 and 1.75, and the median error is lowest between 1.00 and 1.50.
- **"Forgets the spin" is not the same as "slip 1.00".** This filter also lets the ball slide ALONG the wall. With corrected programs it is worse than slip fixed at 1.00 (only away from the wall) by 4.5 mm (2026) and 10.5 mm (2025), and this grows with the angle (below 20, 20 to 45, above 45 degrees: 1.1 / 5.0 / 12.6 and 4.9 / 9.0 / 27.8 mm). So the ball slides away from the wall and keeps rolling along it.
