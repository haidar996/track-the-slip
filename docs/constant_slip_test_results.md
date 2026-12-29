# Locked test: the spin memory against a learned constant slip (simulator C) - results

Rules: `docs/constant_slip_test_design.md` (locked in commit de2db4b, public since 2026-12-28 21:19:00 UTC, commit 4b98710 of track-the-slip, record of GitHub).
Launches: public random number of drand, round 6768756, published 21:35:00 UTC (16 minutes later), base number 2318293661. 500 new launches, recorded until 23:17 UTC.
**Evaluated ONCE on 2026-12-29, 02:19 local time (2026-12-28 23:19 UTC). Never evaluate again.** `verify` before the errors and before the table: nothing changed after the lock.

## Result: primary test and all six secondary tests CONFIRMED

| Test (0.5 s ahead) | ours | rival | difference [95 %] | better in | p |
|---|---|---|---|---|---|
| **Primary:** realistic camera, against the constant slip | 51.8 | 59.5 | **-7.7 [-9.7, -6.1]** | 370 of 486 | 2.7e-40 |
| ideal camera, against the constant slip | 39.2 | 44.1 | -5.0 [-6.0, -4.0] | 331 of 488 | 3.0e-22 (Holm) |
| noise | 40.4 | 46.1 | -5.7 [-6.8, -4.7] | 361 of 488 | 5.3e-35 |
| realistic, plane | 48.1 | 54.9 | -6.8 [-8.6, -5.3] | 346 of 486 | 1.3e-28 |
| silent dropouts | 75.6 | 82.1 | -6.5 [-8.8, -4.6] | 352 of 488 | 5.4e-27 |
| realistic, against forgetting the spin | 51.8 | 59.6 | -7.8 [-9.3, -6.4] | 355 of 486 | 1.6e-29 |
| realistic, only forecasts with a sliding ball at a later bounce | 95.1 | 123.5 | -28.4 [-39.7, -19.6] | 65 of 79 | 7.9e-11 |

Share of the lead over the rolling filter that is lost: constant slip 41 % [33, 51], forgetting 41 % [36, 46] (realistic camera; other cameras 36 to 57 % and 40 to 59 %).
Where: no bounce -0.2 mm [-0.8, +0.5]; ball rolled at every bounce -6.3 [-7.5, -5.2]; slid only at the first bounce -16.1 [-23.4, -9.7]; slid at a later bounce -28.4 [-39.7, -19.6].
Launches with a sliding later bounce: 16 % of the launches, 54 % [41, 65] of the lead. So the paper says "about half", not "mainly" (the development launches had given 65 %).

## Checks
- `independent.py test` (filter rebuilt from the paper's text, constant slip rebuilt from the rules, own scoring and statistics; launches away from the arm): 394 launches, errors equal (largest difference 0.09 mm), -6.67 mm [-9.09, -4.83]; second statistics on all launches -7.68 [-9.76, -6.05], p = 2.7e-40.
- `paper/check_numbers.py` calculates all printed numbers again from `errors.npz` with another bootstrap.

## After the test (analysis, development launches only): why does the memory help even when the ball rolled at every bounce?
`experiments/review_7_2026-12-29/angle_sim.py`, `logs/review7_angle_sim.log`. The gain grows with the angle to the normal of the wall: C 3.5 / 6.6 / 8.5 mm (below 20, 20 to 45, above 45 degrees), B 1.6 / 6.4 / 10.5 mm.
At straight hits the slip is nearly a fixed share of the new speed (a constant can hold it), at oblique hits it is not. Same pattern as the hint on the real balls (nothing below 45 degrees, 5.5 mm above).
Because of this, two sentences of the paper that said "a constant slip is enough if every ball rolls before the wall" were corrected (true for our real balls, not in simulation).
