# Protocol of the final test (test v2)

STATUS: FROZEN

This is step 8 of the plan (`plan_2026-12-23_final.md`, section 5) in detail.
**Accepted by the author on 2026-12-24 and frozen on the same day at 17:25, before any final launch existed.** The checksums of all files (`protocol_v2_files.txt`) and the package versions
(`protocol_v2_versions.json`) were written by `experiments/step_15c_freeze.py write` and are in the same git commit as this text. The scripts refuse to make or to read a final launch when one of them changes.

## 1. The primary test

> On new launches of simulator C with the realistic camera (`all_real`), the slip-aware filter with adaptive friction (`slip+mu`) has a smaller
> error 0.5 s ahead than the best rolling filter (`roll+mu`). Both have learned their numbers on B only.

- Error of one launch: RMS of the distance between forecast and truth over the scored frames.
  Scored is every 6th frame, from 0.1 s after the first detection, while the ball moves with at least 0.05 m/s. This is the rule used since step 3.
- Test: difference per launch, one-sided Wilcoxon signed-rank test, α = 0.05, **and** the 95 % bootstrap interval of the mean difference must be below zero.
  Both must hold. Otherwise the claim is "not confirmed".
- Expected from the development data: −16.4 mm [−20.9, −11.6] with 74 launches.

`roll+mu` is the rolling filter with the lowest validation error on B in `all_real` (60.58 mm; `roll+mu+E` has 60.73 mm).

## 2. Secondary tests

One family with Holm's correction. Always `slip+mu`, always learned on B, always 0.5 s. The opponent is the best rolling filter on the validation launches of B
for this camera condition. Same test as above. **Confirmed** = the corrected p is below 0.05 **and** the whole 95 % interval is on the side of the slip filter.

| # | Set | Camera | Against |
|---|---|---|---|
| 1 | C | ideal | `roll+mu+E` |
| 2 | C | noise | `roll+mu` |
| 3 | C | all_plane | `roll+mu` |
| 4 | C | dropout_silent_noisy | `roll` |
| 5 | C | all_real | KalmanNet (mean of 3 seeds, long training: up to 400 epochs) |
| 6 | B | all_real | `roll+mu` |
| 7 | D | all_real | `roll+mu` |
| 8 | C | all_real | Catch test: `slip+mu` lifts more moving balls than `roll+mu` (section 5) |

**How likely is it that they are confirmed?** With about 490 new launches like the development launches: the primary test and tests 1 to 7 practically always (300 new samples of the development
launches, 100 % each, at the hardest level 0.05 / 8). Test 8 (catch test) is less certain: 97 % if the lead is as large as on the development launches, 59 % if it is a third smaller (section 5). Test 4 has one risk that this estimate does not see: with silent dropouts a few launches
have very large errors with every method (one of 6 rehearsal launches: 350 mm with `roll`, 723 mm with `slip+mu`). If there are many of them, the interval can include zero.

## 3. Always reported, whatever it shows

- All methods, all 5 camera conditions, all horizons (0.2 / 0.5 / 1.0 s), sets A, B, C and D.
- The methods learned on C and tested on C, learned on A and tested on A, and learned on B and tested on A.
  **On A, where balls never slip, the slip filter is worse than the rolling filter** (development: +9.7 mm in all_real when learned on B, +28.5 mm when learned on A). The paper says this openly.
- **The network on the rolling filter, `res(roll+mu)`.** On the development data it finds about 79 % of the gain on C. The paper must show it next to the slip filter.
- **Claim C4 (a network adds little on top of the right motion law):** the difference `res(slip+mu)` − `slip+mu` with its 95 % interval, for C, B and D and all 5 cameras.
  We write "adds little" only where the whole interval lies within **±4 mm** (a quarter of the gain of the motion law on the development data, 16 mm).
  On the development data this holds in 12 of 12 cases without silent dropouts. With silent dropouts it does **not** hold: there the network brings 10 to 17 mm.
  With the test for repeated pictures it holds on C and B, and just misses on D (interval −4.1 to −0.3 mm). The paper must say this.
- With silent dropouts: the filters with and without the test for repeated pictures (`step6_results.md`, section 3; learned on B only). With the test two versions are reported: the numbers in use
  and the numbers learned again with the test, because the IMM profits from it. Test 4 above uses the filters **without** the test.
- Launches that were left out, with the reason. Launches in which the slip filter is worse.

## 4. Data

- 500 new launches for each of A, B, C and D. Every set has its own launches.
- Seeds: rule of Amendment 2 in `frozen_protocol.md`. Script: `experiments/step_15a_make_final.py`.
  With the old seeds this script repeats all 500 development launches of A, B, C and D exactly.
- D has no arm, but all methods believe in the arm base. Launches of D that come near it are left out (rule: `free_of_box`, about 16 % in the development data).
- D is **rendered** with the same camera as the others. The computed detections were only for the development.
- A launch without a scored frame cannot be used. It is left out for all methods.
- If a method gives no number in a scored launch, the launch is **not** left out: it counts as 1000 mm for this method. (This never happened on the development data.)
- The evaluation starts only when all recordings of a set are there. Launches that pooltool cannot compute are listed and reported.

## 5. Catch test

- Script `experiments/step_14a_catch.py`, on the new launches of C, `all_real`. Rule and planner settings: `step7_design.md`.
- Test launches: those in which perfect knowledge lifts a ball that still moves with at least 0.1 m/s.
- **Three draws of the camera noise.** Every method runs three times in every launch, each time with new noise. The three noises are the same for all methods. (Networks: seed k with draw k.)
  Why: with one draw the result depends on luck. On the development launches `roll+mu` lifted 14 % with the first draw, but 19, 19 and 22 % with three others (`step7_results.md`, section 6).
  This is a change of 2026-12-24, 07:30, so before the freeze and before any final launch.
- Measure: share of the runs in which the ball is lifted out of its motion. So one launch counts 0, 1/3, 2/3 or 1.
- Test 8: exact one-sided sign-flip test over the launches. (With one run per method this is exactly McNemar's test.) As always, the 95 % interval must be above zero, too.
- Expected from the development data: 127 of 500 launches can be used (the new set will give about 108 to 146). `slip+mu` lifts 33 %, `roll+mu` 17 %, difference +15.7 points [+9.4, +22.6].
- Chance to confirm this with 127 new launches (`step_14c_catch_noise.py`; hardest level = 0.05 / 8 in Holm's correction):

  | True lead | Level 0.05: one draw → three draws | Hardest level: one draw → three draws |
  |---|---|---|
  | as large as in the development data | 90 % → **99 %** | 72 % → **97 %** |
  | 2/3 as large | 57 % → **81 %** | 29 % → **59 %** |
  | half as large (as with a slow arm, +8 points) | 35 % → **56 %** | 13 % → **31 %** |
- Also reported: constant velocity, IMM, KalmanNet, `res(roll+mu)`, `res(slip+mu)`, perfect knowledge.

## 6. Order of the runs

| Step | Command | Time |
|---|---|---|
| Launches | `step_15a_make_final.py truth`, `truth_d` | about 15 min |
| Recordings | `step_15a_make_final.py render --sets C`, then B, D, A | 1.2 to 1.75 h each with 3 workers (D: 0.7 to 1 h) |
| Evaluation, once | `step_15b_final_test.py eval`, 6 pairs × 5 conditions | about 1 to 1.5 h with 3 workers |
| Catch test | `step_14a_catch.py --methods true --data final`, then the 21 runs that `step_14b_catch_table.py --runs` lists (7 methods × 3 draws) | about 1.6 h with 3 workers |
| Tests and tables | `step_15b_final_test.py stats` | 1 min |

Together 7 to 10 h in 6 parts.

(Measured in two rehearsals with 4 and 6 launches per simulator, from the launches to the statistics. Rehearsal launches have their own seeds and are not used for anything else.
The longer recording times come from the real development recordings: C took 105 min for 494 launches, next to other small jobs, and D 8.8 s per launch.)

- A result file is written once. The script never overwrites it.
- If a run stops for a technical reason (battery, power), it continues with the same seeds.
- The checksums cover all code, all learned numbers, all network weights and the arm model (1021 files). The scripts also stop when a new learned file appears
  or when a package has another version (Python, numpy, scipy, MuJoCo, torch, OpenCV, pinocchio, pooltool, compiler, graphics driver). So: **no system updates between the freeze and the last run.**
- Is this list complete? Yes: `strace` recorded all 934 files that a small rehearsal opened, and `step_15d_opened_files.py` compared them with the list. (Before this check 10 files were missing.)
- If a real error in the code is found after the freeze, we stop. The error, the correction and both results are reported.
- No method, number or rule is changed after the first final launch was rendered.

## 7. Decisions before the freeze (the author, 2026-12-24)

All proposals of the draft were accepted:

1. The primary test and the 8 secondary tests.
2. Test 8 uses three draws of the camera noise per launch instead of one.
3. The opponent in test 8 is `roll+mu`. Constant velocity (the assumption of the teammate's planner) is only in the table, because it is very easy to beat.
4. The limit for "a network adds little" is ±4 mm. The December plan had no limit for this claim.
