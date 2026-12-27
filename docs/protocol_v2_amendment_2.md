# Amendment 2 to protocol v2 (IN FORCE)

**Written on 2026-12-26, after the results of parts 1 to 5 of the final test, before any catch run on a final launch.** (No file of a catch run on a final launch exists; the planner has only seen development launches.)
The locked file `protocol_v2.md` (commit `3c3be2d`) is not changed. This amendment replaces point 3 of `protocol_v2_amendment_1.md`.

## 1. What changes and why

1. **Decision of the user (2026-12-26):** the catch test is made only with a modern planner. The planner of the locked test 8 is an older type (one polynomial motion to one meeting point), and a comparison that is published now should not rest on it.
2. **Test 8 is therefore not run.** It stays in the Holm correction of the 8 tests and counts there as *not confirmed* (p = 1). So leaving it out cannot make any other test look better: the seven other tests keep the strict correction for 8 tests.
3. **The catch test with the modern planner is a new, additional test** with its own p-value. The paper says openly that it was added after the forecast results were known and before any catch run on a final launch.
4. The old test on the development launches (33 % of the moving balls lifted against 17 %) is not used as a result in the paper.

## 2. The new test

- **Planner:** the MPPI planner that the user provided, unchanged, with our adapter in mode `lean` (free view for the fixed camera, `planner_hiding_2026-12-26.md`). All settings are committed before the first run on a final launch. They were chosen only with perfect knowledge and with artificial errors, never with a compared filter.
- **Launches:** the 500 final launches of simulator C, camera `all_real`, three noise draws per launch, the same seeds as in part 6 of the protocol.
- **Which launches count (rule of test 8, unchanged):** those in which the planner, with perfect knowledge, lifts a ball that still moves with at least 0.1 m/s. No compared filter takes part in this choice.
- **Measure (rule of test 8, unchanged):** share of the runs in which the ball is lifted out of its motion. One launch counts 0, 1/3, 2/3 or 1.
- **One attempt per launch (rule of test 8, unchanged):** the planner could try again after a miss, but only the first closing counts.
- **Test (rule of test 8, unchanged):** `slip+mu` against `roll+mu`, exact one-sided sign-flip test over the launches, p < 0.05, and the 95 % interval must be above zero. It is one additional test, so it needs no correction for several tests; it is reported apart from the 8 tests.
- **For the table only (no test):** `imm+mu`, KalmanNet, constant velocity, perfect knowledge; also the share lifted at all and the time until the grasp.
- Every method gives the planner only its forecast of the ball. The planner has no own model of the ball.
- **The result is reported in any case,** also when the slip filter is not better.

So the planner is the only thing that changes against test 8. The launches, the noise draws, the measure, the single attempt and the test stay as they were locked.

## 3. Can this test tell the filters apart?

Checked in a full rehearsal on 102 development launches (`catch_run.py table dev`, `logs/catch_mppi_rehearsal_table.log`), only with artificial errors. 0.82 and 1.11 are the sizes of the errors of `slip+mu` and `roll+mu` against the mean of the real filters.

| | Lifted while still rolling | Lifted at all | Time to the grasp (never = 9 s) |
|---|---|---|---|
| Perfect knowledge (54 of 102 launches count) | 100 % | 100 % | 2.74 s |
| Artificial error 0.82 | 56.2 % | 87.0 % | 4.13 s |
| Artificial error 1.11 | 40.7 % | 82.1 % | 4.53 s |

Difference +15.4 points [+6.8, +24.1], p = 0.0008. On the 24 counted launches that were never used for the settings: 64 % against 44 %.
**If the real lead is like this, a test with 54 new launches confirms it with a chance of 92 %** (27 launches: 66 %). So rule 2 below applies: the measure stays.
The limit of this check: the artificial error has the size of the real errors, but not every detail of them.

The rehearsal was made three times. After the first one, two light contacts between arm links were repaired (5 mm safety gap); the second one showed that this repair spoiled one lifting; the third one has no contact and no run with an error. The numbers above changed by less than 1 point between the three.

**Rule for the decision, written on 2026-12-26 02:39, before the table of the rehearsal was made:**

1. Technical condition: no contact of the arm with itself or the floor, no run with an error. Otherwise repair first and repeat the rehearsal.
2. If the chance to confirm the lead with the expected number of final launches is at least 80 %, the measure stays "lifted out of the motion", as in test 8.
3. If it is lower, the same calculation is made for the time until the grasp (never lifted = 9 s). The measure with the higher chance becomes the test, the other one is reported beside it. This choice uses only artificial errors on development launches.
4. The test is run in any case and reported in any case. A low chance is stated in the paper.
5. (Added 2026-12-26 04:42, before any final launch.) In the final runs nothing is repaired any more. Contacts of the arm with itself or the floor are counted and reported for every method, and the runs stay in the test as they are.

**In force since 2026-12-26 04:58.** The user's instruction of 2026-12-26 was to go on without questions and to decide ("make your decisions"). On this basis Claude accepted the amendment, before any catch run on a final launch. The user has not read it line by line yet.
The settings are locked in `docs/catch_mppi_lock.json` and committed before the first run.
