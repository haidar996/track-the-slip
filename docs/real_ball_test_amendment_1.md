# Amendment 1 to the rules of the test on real balls: the IMM as a second opponent

STATUS: LOCKED

**Written and locked on 2026-12-25, after the first lock (12:08, commit `ede19a6`) and before any of the new matches was read.** The exact time is the time of the git commit that contains this text.
The text of `real_ball_test_design.md` is not changed. Where this amendment says something else, the amendment counts.

## 1. Why

The locked test compared only our own filters. A reviewer will ask for the strongest classical opponent of the main test, the IMM (interacting multiple models: one Kalman filter for rolling, one for sliding, no spin).
In the main test on C it had 71.2 mm, the rolling filter 73.7 mm and the slip filter 54.7 mm (`final_test_results_2026-12-25.md`).

## 2. What is added

1. **Two more methods:** `imm` and `imm+mu` (with adaptive friction), with the filter program of the main test, unchanged. They stand in every table. Only for information: `imm+mu` with the numbers from simulator B.
2. **Secondary test 5:** `slip+mu` against `imm`, 0.5 s ahead. The same rule as in the other tests.
3. **Holm's correction** now covers five secondary tests instead of four. This makes it a little harder to confirm the other four.

**Not changed:** the primary test, the 20 matches, the rule for more matches, the rules for the data, the secondary tests 1 to 4, and the numbers of our filters.

## 3. How the opponent was chosen

The rule was written into `RESUME.md` at 12:12, before any IMM had learned on a real ball: the opponent is the variant with the smaller mean error on the old matches, so the harder one for us.
`imm` has 72.5 mm and `imm+mu` 73.3 mm, so it is `imm`. The rehearsal program checks this choice.

## 4. How the IMM learned

- Exactly like our filters: the same 90 old hits, the same learning program, 200 steps, three starts, the start with the smallest learning error counts, one match left out at a time (`real_learn_imm.py`, 54 runs, no skipped step).
- **Did it learn long enough?** Yes. With twice as many steps the learning error on all 90 hits falls only from 69.1 to 68.6 mm (`imm`), from 68.9 to 68.4 mm (`imm+mu`), and from 61.4 to 61.1 mm (`slip+mu`).
- Two of the locked numbers of `imm` end at their natural limit of 0: the probability that the ball slides at the start of a recording, and the fall of the restitution with speed.

## 5. Result on the old matches

Each match is forecast with numbers that were learned without it.

| Mean error in mm | 0.2 s | **0.5 s** | 1.0 s | 0.5 s, forecasts made after the hit |
|---|---|---|---|---|
| `roll+mu` | 27.3 | 75.3 | 126.6 | 86.0 |
| `imm` | 26.6 | **72.5** | 127.7 | 81.0 |
| `imm+mu` | 26.6 | 73.3 | 128.2 | 81.7 |
| `slip+mu` | 24.7 | **63.1** | 124.2 | 60.2 |
| `imm+mu`, numbers from simulator B | 37.6 | 97.8 | 174.8 | 98.4 |

- **`slip+mu` against `imm`: −9.4 mm [−14.5, −3.2], −13 %, p = 7e-7, better in 69 of 90 hits and in 8 of 8 matches.** Against `imm+mu`: −10.2 mm [−16.0, −3.2].
- The IMM is a little better than the rolling filter (−2.8 mm [−4.1, −1.2]), as in the main test.
- **1.0 s ahead there is no clear difference** (−3.5 mm [−6.8, +1.3]).
- These are learning data, corrected after the first result was seen (`real_ball_test_design.md`, section 6). Only the new matches can decide.

## 6. How likely is it that test 5 is confirmed?

600 samples of 20 matches, drawn from the old ones, at the hardest level of Holm's correction (0.05 / 5):

| True difference | Confirmed |
|---|---|
| as large as in the old matches (−9.4 mm) | 100 % |
| 2/3 as large | 82 % |
| half as large | 33 % |
| 1/3 as large | 17 % |
| none (false alarm) | 2 %; 5 % if the sign of every match is random |

Without the match with 36 hits the difference is only −4.3 mm, but in every match. New matches like these would still confirm it (100 %).

## 7. Still not in this test

KalmanNet, the GRU and the network on top of a filter. In simulation, networks needed many more than 90 launches (`step5_results.md`, section 6: KalmanNet learns almost nothing from 25 launches, and the network on the rolling filter gets better up to 350).
The paper must say that the real balls were tested without them.

## 8. Programs

- Changed: `real_test.py` (two methods, test 5, Holm over five tests, online check of the IMM) and `real_test_rehearsal.py`. New: `real_learn_imm.py`. The difference to the first lock can be seen in git.
- `real_ball_test_files.txt` was written again. The old list is in commit `ede19a6`. The checksums of our filters, their numbers and the data programs are the same in both lists.
- The rehearsal was repeated (`logs/real_ball_test_rehearsal_2.log`): the known results come out with 0.0 mm difference, all filters agree with their online versions to 2e-11 mm, a second simple program gives the same statistics,
  and the first match went the whole way again (3 hits: `imm` 68.7, `slip+mu` 55.8 mm, which proves nothing).
