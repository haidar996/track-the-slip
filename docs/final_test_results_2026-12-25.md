# Final test (test v2): results of the forecast tests

Protocol: `protocol_v2.md`, frozen on 2026-12-24 at 17:25 (commit `3c3be2d`), before any of these launches existed. All 1021 locked files were unchanged before and after the evaluation.
Recordings: 500 new launches in each of the four simulators (A, B, C, D), all checked. Evaluation: 2026-12-25, 01:47 to 02:18, 30 of 30 jobs without a failure. Statistics: 02:18.
Full tables: `logs/step8_final_stats_without_catch.log`. Errors per launch: `outputs/step8/final_<pair>_<condition>.json`.

**The catch test (secondary test 8) is still missing.** It waits for the modern planner. After it, the statistics run once more, because the Holm correction needs all 8 tests.

## 1. Primary test: CONFIRMED

Learned in simulator B, tested on 500 new launches in simulator C (MuJoCo contact), realistic camera, forecast 0.5 s ahead:

| | Rolling filter (`roll+mu`) | Slip filter (`slip+mu`) | Difference |
|---|---|---|---|
| Mean error | 73.7 mm | **54.7 mm** | **−19.0 mm** [−20.9, −17.0], −26 % |

Better in 405 of 484 scored launches, one-sided Wilcoxon p = 7e-56. The rule (p < 0.05 and the whole 95 % interval below zero) is met.
(16 launches have no scored forecast: these balls start with 0.1 or 0.2 m/s and stop within 0.2 s.)

## 2. Secondary tests: 7 of 7 confirmed (Holm over 7, the 8th is missing)

| Test (0.5 s) | Against | Difference | 95 % interval | Better in | p (Holm) |
|---|---|---|---|---|---|
| C, ideal camera | roll+mu+E | −13.5 mm | −15.3 to −11.7 | 396 of 487 | 9e-42 |
| C, noise | roll+mu | −14.9 mm | −16.4 to −13.4 | 417 of 487 | 3e-52 |
| C, all_plane | roll+mu | −14.8 mm | −16.6 to −12.9 | 415 of 484 | 5e-47 |
| C, silent dropouts | roll | −8.7 mm | −11.4 to −5.5 | 388 of 487 | 3e-36 |
| C, all_real | KalmanNet | −21.2 mm | −24.0 to −18.3 | 408 of 484 | 1e-59 |
| B, all_real | roll+mu | −15.6 mm | −17.6 to −13.7 | 428 of 492 | 8e-62 |
| D, all_real | roll+mu | −8.2 mm | −9.5 to −6.8 | 314 of 409 | 3e-31 |

## 3. All methods, realistic camera (all_real), mean error 0.5 s ahead in mm

| Method (learned on B) | C (main) | D | B | A (never slides) |
|---|---|---|---|---|
| constant velocity | 406.1 | 363.5 | 373.7 | 531.2 |
| GRU, 350 launches | 109.6 | 92.3 | 106.6 | 163.4 |
| GRU, 1500 launches | 94.7 | 81.1 | 91.5 | 149.2 |
| KalmanNet | 75.9 | 61.7 | 65.4 | 117.4 |
| IMM + mu | 71.2 | 53.9 | 60.3 | **90.3** |
| roll + mu | 73.7 | 56.1 | 62.5 | 99.7 |
| **slip + mu** | **54.7** | 47.9 | 46.9 | 108.5 |
| network on roll + mu | 60.2 | 50.4 | 52.9 | 100.9 |
| network on slip + mu | 55.5 | **45.6** | 46.0 | 104.0 |
| slip + mu + E | 54.9 | 46.2 | **45.2** | 103.7 |

The development launches had given nearly the same: C 72.8 → 56.4, D 56.9 → 47.6, B 60.6 → 44.6, A 95.9 → 105.6 (roll+mu → slip+mu). So the lead was not a lucky choice of launches.

## 4. Results against us, to be reported in the paper

- **Simulator A: the slip filter is worse** (learned on B: 108.5 against 99.7 mm; learned on A: 79.5 against 56.8 mm). In A the ball never slides, so the slip filter assumes something that does not exist there. The real balls of `real_ball_check_2026-12-25.md` do not move like A.
- **Silent dropouts:** the lead in C falls to 8.7 mm, and the network on the slip filter is clearly better than the slip filter alone (64.2 against 79.5 mm). So claim C4 ("a network adds little") does **not** hold in this condition.
  It holds there, too, when both get the simple test for repeated pictures: slip+mu falls from 79.5 to **46.3 mm**, and the network changes it by only +0.6 mm [+0.0, +1.1].
- **Restitution (+E):** estimating the bounce online helps in D and B by 1.7 mm and changes nothing in C.
- In D and B, three variants are close together. "The slip filter has the smallest error" is true for C only; elsewhere its variants (network, +E) are 1 to 2 mm better.

## 5. Open

1. Catch test with the modern planner (part 6), then the statistics again with all 8 tests.
2. The user decides if the test for repeated pictures goes into the paper as a part of the method (results are in the log, marked "(test)").
