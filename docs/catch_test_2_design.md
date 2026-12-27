# Second, larger catch test: rules

Written on 2026-12-26, before any launch of this test existed. Program: `experiments/catch_2/big.py`. Checksums: `docs/catch_test_2_files.json`.
The user asked for a larger test on 2026-12-26 ("if you want to make it bigger test make it"). The assistant fixed the rules; the user has not read them line by line.

## 1. Why a second test, and what it may not do

The first catch test (49 launches) was not confirmed: 43.5 against 34.0 %, +9.5 points [-2.0, +21.1], p = 0.079. It had too few launches for a lead of this size.
- The first result stays in the paper as it is. Its launches are not used again, and nothing is added to it.
- The paper says that the second test was planned **because** the first one was not confirmed, and that its size was calculated from the first one.
- This is the last catch test of this paper. There is no third one, whatever the result is.

## 2. What is the same as in the first test

The planner, our adapter with all its settings (fingerprint `bcba4b2d5e73e407`), the filters and their constants (learned on B), simulator C, the camera `all_real`, three noise draws per launch, one attempt per launch, and the measure: share of the balls that are lifted while they still roll with at least 0.1 m/s.

## 3. What is different

- **3500 new launches** (7 sets of 500, rule of the final test with base numbers 20270301 to 20270307, new camera noise). The number is fixed. About 340 of them should count (49 of 500 in the first test).
- **Order of the work, to save time:** which launches count is decided first, by the planner with perfect knowledge of the ball. For this step the pictures are computed, not rendered (`step_9f_make_d_records.py`; the planner needs only the times and whether the ball is seen). Then only the launches that count are recorded with the rendered camera, and all filters run on these recordings. No compared filter takes part in the choice.
- Methods: slip filter, rolling filter, IMM. KalmanNet and constant velocity were clearly behind and are left out to save time.

## 4. Tests

- **Primary:** slip filter against rolling filter, lifted while rolling. Exact one-sided sign-flip test over the launches, p < 0.05, **and** the 95 % interval above zero.
- **Secondary (Holm over 3):** (1) lifted at all, (2) time until the grasp (never = 9 s; sign-flip test with 200 000 random draws), both against the rolling filter; (3) slip filter against IMM, lifted while rolling. The first two come from the first test, where they were only described.
- Also reported: every draw, share that never closed the hand, contacts of the arm with itself and the floor.
- Nothing is repaired or left out in the test. If a program stops, the same command goes on with unchanged files.

**Chance to confirm** (from the scatter of the first test, 0.43 per launch, 340 launches): about 99 % for a true lead of 9.5 points, about 90 % for 7 points, about 70 % for 5 points.

## 5. Afterwards

One evaluation, after all 7 sets are ready; no result is looked at before. Both tests are reported in the paper, whatever the second one shows.
If it is not confirmed, the paper says that a benefit for the catch is not shown and is probably small.
If the difference is confirmed but small, the paper gives its size and does not call it large.

## 6. Rehearsal

On one more set (base number 20270300) that is not part of the test: see `logs/catch_2_rehearsal.log`. Only technical numbers are shown there, no comparison of the filters.

Result of the rehearsal (13:08 to 14:03): 66 of 500 launches count, 594 runs of the three filters, no run with an error, no contact of the arm with itself, 4 runs with floor contact (IMM 3, slip filter 1). These contacts also happened in the first test (6 of 735 runs). Nothing is changed because of them: planner and adapter must be the same as in the first test, and contacts are reported.
Computed and rendered pictures have the same times and see the ball in the same pictures; the measured places differ by 0.7 mm (median).
The filters were not compared, and nobody looked at their success.
Time: about 55 minutes per set. If more than 340 launches count, all of them are used.
