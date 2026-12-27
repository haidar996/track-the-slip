# Result of the catch test with the modern planner

Evaluated **once**, on 2026-12-26 at 05:39, with the locked programs (fingerprint `bcba4b2d5e73e407`, commit `b567162`, made before the first final launch). Rules: `protocol_v2_amendment_2.md`. Full output: `logs/catch_mppi_final_table.log`.

## 1. The answer

> **NOT CONFIRMED.** With the forecast of the slip filter the arm lifts 43.5 % of the balls while they still roll, with the rolling filter 34.0 %: **+9.5 points [-2.0, +21.1], p = 0.079** (better in 20, worse in 12 of 49 launches). The interval contains zero.

This does not show that the filters are equal, either. The data fit a lead of 20 points as well as none.

## 2. All methods (49 launches, three noise draws)

| Method | Lifted while rolling | Lifted at all | Never closed | Time to the grasp (never = 9 s) | Hand to ball at the first closing, median (90 %) |
|---|---|---|---|---|---|
| Perfect knowledge | 100 % (by the rule) | 100 % | 0 % | 2.98 s | 1.5 (3.9) mm |
| **Slip filter** | **43.5 %** | 85.7 % | 11.6 % | 4.47 s | 3.7 (8.8) mm |
| IMM | 36.1 % | 82.3 % | 15.0 % | 4.68 s | 3.4 (8.7) mm |
| Rolling filter | 34.0 % | 76.9 % | 20.4 % | 4.92 s | 4.3 (10.3) mm |
| KalmanNet | 30.6 % | 68.0 % | 29.3 % | 5.49 s | 5.5 (12.2) mm |
| Constant velocity | 4.1 % | 26.5 % | 62.6 % | 7.99 s | 9.8 (40.9) mm |

For information, **not tests** (they were announced as "for the table only"; with two of them the interval is on our side, but choosing them now would be choosing after the result): lifted at all +8.8 points [+2.7, +15.7]; time to the grasp -0.45 s [-0.90, -0.04].

## 3. Possible reasons

- The lead was smaller than in the rehearsal with artificial errors (+9.5 against +15.4 points), and 49 launches are few. The stated chance of 92 % was for the larger lead. The artificial errors had the right mean size, but the planner does not only feel the size.
- The camera sees the ball almost until the closing, so the planner can correct wrong forecasts. This is good for the robot, but it probably makes the test less sensitive to the filter.

## 4. What must be said with it

- **Contacts:** in 6 of 735 runs the arm touched the floor (KalmanNet 3, constant velocity 1, IMM 1, rolling filter 1), in one of them also itself; none with the slip filter or with perfect knowledge.
- **One stuck arm counts against our opponent.** With the rolling filter, launch 146, draw 1, the arm was stuck on itself and the floor and never closed the hand. By the rule nothing is repaired or left out. Without this launch: +7.6 points [-4.2, +18.8], p = 0.13. If this run is counted as caught: +8.8 points, p = 0.089. The decision is the same in all cases.
- **Test 8 of the protocol** (old planner) was not run and counts as not confirmed (p = 1). With 8 instead of 7 tests every Holm value of the others grows by a factor of at most 2; the largest was 3e-31, so all seven stay confirmed.
- Simulation only, ball on a flat floor, one planner, launches of simulator C.

## 5. What would decide it

A new test with its own locked rules and new launches, never these 49 again and never "a few more". With a true lead of 9.5 points and the measured scatter (43 points per launch), about 160 counting launches give a chance of 80 %, that is about 1600 new launches of the present kind, or fewer if only launches with a catchable ball are recorded. Both results would have to be reported. This is not started.
