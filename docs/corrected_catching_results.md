# Results: networks and catching tests again, with corrected programs

Rules: `corrected_catching_design.md` (sha256 starts `eee5a47e3e14ea38`, written 2026-12-31 19:01, before the first run at 19:08). An analysis of known data, no test. The locked tests stay as they were evaluated.

**State: finished. Part B (networks) on 2026-12-31 at 20:25; part A (both catching tests) on 2027-01-01 at 02:08. In short: neither catching test changes its answer; three of 39 comparisons with networks do, all against our filter.**

## B. Networks on a filter

Program `experiments/corrected_catching_2026-12-31/networks.py` (sha256 starts `f657ed69453816a4`, 19:13, not changed since), log `logs/corrected_networks_run.log` (50 jobs, 78 minutes), table `logs/corrected_networks_table.log`, results `outputs/corrected_networks/result.json`.

### Answer
- **39 comparisons, 3 change their answer, all on the real balls and all to the disadvantage of our filter:**
  1. 2026, few hits (90): the network on the rolling filter is now clearly better than the slip filter (tested: no clear difference).
  2. 2026, many hits: the network on the slip filter is no longer clearly better than the network on the rolling filter.
  3. 2025, many hits: the same.
- Simulation: none of 16 comparisons changes, the means of the networks change by less than 1 mm.
- Still true with corrected programs: the network on the slip filter has the smallest mean error 0.5 s ahead at both events; the 27 of 30 intervals of section 7.3 lie below zero (the same 27).

### Why
- 2026: mainly one hit (No. 17). The error of the program shifts the rolling filter there (178 instead of 88 mm); the network that reads its state is wrong by 337 mm (many hits) and 444 mm (few hits) instead of 67 and 70 mm. Without the five hits at which the rolling filter changes by more than 5 mm, the TESTED programs give the two new answers, too: -1.2 [-2.3, +0.3] and +6.3 [+3.3, +9.7].
- 2025: no single hit. The three learning runs on the corrected rolling filter end closer together (62.9 / 63.8 / 63.3 instead of 62.9 / 64.3 / 65.2 mm).
- Seen while checking: with the 40 hits of 2025, two of the three learning runs on the slip filter end at epoch 0, without any correction (tested and corrected). The network on the slip filter is as good as the filter there because it changes almost nothing. The paper says this now.

### Checks
- B1: the stored networks on the tested filters repeat the stored errors in all 15 combinations (largest difference 5e-07 mm).
- B2: learning with the tested programs repeats the stored errors of every hit (difference 0.0 mm) in all four runs of `net_fair.py`. For the two networks with few hits on the rolling filter (`net25.py small`) this check had been forgotten in the program. It was found at 20:33, after the table had been read, and done at once (`few_tested.py`, log `logs/corrected_networks_few_tested.log`): **passed**, difference 0.0 mm for both, 202 s.
- Files: all 96 weight files of the networks for real balls were loaded again on 2027-01-01 and forecast the test hits; they give the stored errors of every hit exactly (`weights.py`, log `logs/corrected_networks_weights.log`). With two learning runs exchanged on purpose this check fails, as it must.
- Seen too early: at 19:51 the last lines of the log showed one finished corrected job (2025, slip filter: 63.3 against 61.8 mm, -1.5 [-3.3, +0.2]). Rules and program were older than this result, and nothing was changed afterwards.

### Comparisons, real balls, 0.5 s ahead if not named (mm, 95 % interval; negative = the first one is better)

| Comparison | Tested programs | Corrected programs | |
|---|---|---|---|
| 2026: slip minus network on rolling, few, 0.5 s | +4.8 [-0.2, +9.5] no clear difference | +6.6 [+3.5, +10.0] worse | **changed** |
| 2026: slip minus network on rolling, many, 0.5 s | +6.7 [+2.7, +10.6] worse | +9.0 [+6.6, +11.9] worse |  |
| 2026: slip minus network on rolling, only the other event, 0.5 s | -9.9 [-15.3, -4.9] better | -8.8 [-12.1, -5.3] better |  |
| 2026: network on slip, few minus network on rolling, few, 0.5 s | -2.3 [-6.7, +1.6] no clear difference | -0.4 [-2.7, +2.0] no clear difference |  |
| 2026: network on slip, many minus network on rolling, many, 0.5 s | -2.6 [-5.6, -0.2] better | -0.4 [-1.6, +1.2] no clear difference | **changed** |
| 2026: network on slip, few minus slip, 0.5 s | -7.0 [-9.2, -5.3] better | -7.0 [-9.2, -5.3] better |  |
| 2026: network on slip, many minus slip, 0.5 s | -9.3 [-11.8, -7.2] better | -9.4 [-11.9, -7.2] better |  |
| 2026: network on rolling, few minus rolling, 0.5 s | -14.2 [-18.3, -10.4] better | -15.5 [-18.7, -13.0] better |  |
| 2026: network on rolling, many minus rolling, 0.5 s | -16.1 [-19.8, -12.8] better | -17.9 [-21.1, -15.2] better |  |
| 2026: network on slip, few minus rolling, 0.5 s | -16.5 [-19.3, -13.5] better | -16.0 [-18.7, -13.3] better |  |
| 2026: network on slip, many minus rolling, 0.5 s | -18.8 [-21.7, -15.7] better | -18.4 [-21.2, -15.5] better |  |
| 2025: slip minus network on rolling, few, 0.5 s | -18.6 [-28.5, -9.5] better | -18.5 [-28.3, -9.4] better |  |
| 2025: slip minus network on rolling, many, 0.5 s | +1.1 [-1.0, +3.6] no clear difference | +1.9 [-0.2, +4.4] no clear difference |  |
| 2025: slip minus network on rolling, only the other event, 0.5 s | -11.7 [-15.0, -7.9] better | -10.8 [-13.9, -7.1] better |  |
| 2025: network on slip, few minus network on rolling, few, 0.5 s | -18.0 [-26.8, -9.9] better | -17.9 [-26.5, -9.8] better |  |
| 2025: network on slip, many minus network on rolling, many, 0.5 s | -2.5 [-4.2, -0.6] better | -1.5 [-3.3, +0.2] no clear difference | **changed** |
| 2025: network on slip, few minus slip, 0.5 s | +0.6 [-0.6, +1.8] no clear difference | +0.6 [-0.6, +1.9] no clear difference |  |
| 2025: network on slip, many minus slip, 0.5 s | -3.6 [-5.1, -2.3] better | -3.4 [-4.9, -2.1] better |  |
| 2025: slip minus network on rolling, many, 1.0 s | -7.7 [-13.6, -1.6] better | -7.1 [-12.5, -1.5] better |  |
| 2025: network on rolling, few minus rolling, 0.5 s | -10.2 [-21.5, +1.4] no clear difference | -10.2 [-21.5, +1.4] no clear difference |  |
| 2025: network on rolling, many minus rolling, 0.5 s | -29.9 [-34.7, -25.7] better | -30.5 [-35.6, -26.0] better |  |
| 2025: network on slip, few minus rolling, 0.5 s | -28.2 [-34.0, -22.9] better | -28.1 [-33.9, -22.6] better |  |
| 2025: network on slip, many minus rolling, 0.5 s | -32.4 [-37.3, -27.7] better | -32.0 [-37.0, -27.3] better |  |

### Comparisons, simulation, 0.5 s ahead, learned on B

| Comparison | Tested programs | Corrected programs | |
|---|---|---|---|
| B_C all_real: slip filter minus network on rolling | -5.5 [-7.0, -4.0] better | -5.6 [-7.1, -4.2] better |  |
| B_C all_real: network on slip minus slip filter | +0.8 [+0.5, +1.1] within 4 mm | +0.9 [+0.6, +1.2] within 4 mm |  |
| B_C ideal: network on slip minus slip filter | -0.5 [-0.9, -0.1] within 4 mm | -1.3 [-1.8, -0.9] within 4 mm |  |
| B_C noise: network on slip minus slip filter | +0.6 [+0.3, +0.8] within 4 mm | +0.6 [+0.3, +0.9] within 4 mm |  |
| B_C all_plane: network on slip minus slip filter | +1.1 [+0.8, +1.5] within 4 mm | +1.2 [+0.8, +1.5] within 4 mm |  |
| B_C dropout_silent_noisy: network on slip minus slip filter | -15.3 [-19.5, -11.6] better | -15.6 [-19.8, -11.9] better |  |
| B_C dropout_silent_noisy: with the test for repeated images: network on slip minus slip filter | +0.6 [+0.0, +1.1] within 4 mm | +0.6 [+0.0, +1.1] within 4 mm |  |
| B_D all_real: network on slip minus slip filter | -2.4 [-2.7, -2.0] within 4 mm | -2.3 [-2.7, -2.0] within 4 mm |  |
| B_B all_real: network on slip minus slip filter | -0.9 [-1.4, -0.5] within 4 mm | -0.9 [-1.4, -0.4] within 4 mm |  |
| B_B ideal: network on slip minus slip filter | -1.2 [-1.7, -0.7] within 4 mm | -1.5 [-2.0, -0.9] within 4 mm |  |
| B_B noise: network on slip minus slip filter | -0.5 [-1.2, +0.6] within 4 mm | -0.5 [-1.2, +0.6] within 4 mm |  |
| B_B all_plane: network on slip minus slip filter | -0.7 [-1.1, -0.3] within 4 mm | -0.7 [-1.1, -0.3] within 4 mm |  |
| B_D ideal: network on slip minus slip filter | -2.7 [-3.1, -2.3] within 4 mm | -3.0 [-3.4, -2.6] within 4 mm |  |
| B_D noise: network on slip minus slip filter | -2.6 [-2.9, -2.2] within 4 mm | -2.6 [-2.9, -2.2] within 4 mm |  |
| B_D all_plane: network on slip minus slip filter | -2.6 [-3.0, -2.2] within 4 mm | -2.6 [-3.0, -2.2] within 4 mm |  |
| dev_C all_real: slip filter minus network on rolling | -3.4 [-7.1, +0.5] no clear difference | -3.7 [-7.3, +0.3] no clear difference |  |

### Mean errors on the real balls, tested -> corrected, 0.2 / 0.5 / 1.0 s (mm)

| | 2026 | 2025 |
|---|---|---|
| rolling | 33.8 -> 33.5 / 84.1 -> 83.6 / 150.7 -> 150.7 | 33.1 -> 33.0 / 94.0 -> 93.9 / 139.0 -> 139.0 |
| slip | 30.9 -> 30.9 / 74.7 -> 74.7 / 139.6 -> 139.6 | 25.0 -> 25.0 / 65.3 -> 65.2 / 119.7 -> 119.7 |
| network on rolling, few | 27.9 -> 26.9 / 69.9 -> 68.1 / 136.4 -> 136.5 | 27.5 -> 27.4 / 83.8 -> 83.7 / 140.6 -> 140.6 |
| network on rolling, many | 26.7 -> 26.0 / 68.0 -> 65.7 / 132.7 -> 131.9 | 24.1 -> 23.8 / 64.2 -> 63.3 / 127.4 -> 126.8 |
| network on rolling, only the other event | 33.2 -> 33.0 / 84.5 -> 83.5 / 152.3 -> 153.4 | 29.7 -> 28.5 / 77.0 -> 76.0 / 148.5 -> 148.9 |
| network on slip, few | 27.0 -> 26.9 / 67.6 -> 67.6 / 136.0 -> 136.0 | 25.6 -> 25.6 / 65.8 -> 65.8 / 128.6 -> 128.6 |
| network on slip, many | 25.8 -> 25.7 / 65.3 -> 65.3 / 132.3 -> 133.8 | 23.3 -> 23.4 / 61.7 -> 61.8 / 123.1 -> 122.8 |

### In the paper
The numbers of the tested programs stay in tables, figures and abstract, but **the paper claims only what holds with both programs**. Changed: abstract, the checks after the tests, the section on networks, the guide, discussion and conclusion; the appendix on the program error has a new paragraph "The networks".

## A. The two catching tests

Program `experiments/corrected_catching_2026-12-31/catching.py` (sha256 starts `e67636efbad594f0`, not changed since before the first run), helper `helper.py` (`cc6157d6b44ac4a4`), runs `logs/corrected_catching_run.log` (31 December 19:08 to 20:09, and 23:33 to 02:07 on 1 January 2027; two at the same time), check `logs/corrected_catching_check.log`, table `logs/corrected_catching_table.log`, results `outputs/corrected_catching/result.json` and `single_runs.csv` (every run, before and after).

### Answer
- **Neither test changes its answer.**
  - Second test: all four comparisons meet the rule of the test again, with the same sign. The advantage over the rolling filter is +12.2 points [+8.9, +15.5] instead of +12.4 [+9.1, +15.8].
  - First test: again not confirmed, and the advantage is smaller: +6.8 points [-4.8, +18.4], p = 0.16, instead of +9.5 [-2.0, +21.1], p = 0.079.
- **What does change:** two columns of the first test that were never tested ("for the table only"). With the tested programs their intervals were on our side (lifted at all +8.8 points [+2.7, +15.6]; time -0.45 s [-0.90, -0.04]). With corrected programs they contain zero (+6.8 [-0.7, +14.3]; -0.36 s [-0.83, +0.09]). The paper had never claimed this advantage; its appendix on the program error now says that it is gone.

### How much changes, and why
- In 2780 of the 4500 runs at least one answer of the filter changes, in 416 by more than 1 mm, in 389 by more than 10 mm, in 6 by more than 1 m.
- In 53 runs the result (lifted while rolling or not) changes. In 51 of them a forecast moves by more than 10 mm, in one by 6.3 mm (slip filter, first test, launch 322, draw 2).
- **One result changes by chance alone:** IMM, first test, launch 334, draw 2. The answers differ only in the last digits (1e-12 mm), and still the arm takes another path. The planner with its random samples and contacts makes the smallest differences grow. So a single run is partly chance, and only the mean of many runs counts.
- First test: the smaller advantage comes from four runs. Slip filter: launch 322, draws 1 and 2, no longer. Rolling filter: launch 14, draw 0, and launch 322, draw 1, now lifted. Three of the four belong to launch 322. With 49 launches one launch moves the result by up to 2 points; that is why the second, larger test was needed.
- It was right to repeat all runs. The count made before this run (19 % of the runs of the second test with a changed forecast) did not see the very small changes: 58 % of these runs have some change, 9 % one of more than 1 mm.

### Checks
- A1: the 1720 runs without a changed answer are identical to the stored runs in every number except the computing times.
- A2: no run is missing, no run has an error.
- The four comparisons calculated again from `single_runs.csv` by a separate small program (`from_single_runs.py`: own bootstrap, own sign-flip test; it runs from the public repository alone): the same means, limits of the intervals within 1.5 points or 0.015 s (other random numbers), p-values agree.
- No share and no mean was looked at before all 4500 runs were there and A1 had passed (02:08). Two early looks at 23:34 and 00:44 showed only counts of runs.
- **The text for the paper:** a first wording was prepared at 23:35, before any result was known. It said "No comparison changes its result" and did not think of the two columns that were not tested. After the results it was written again by hand (`into_papers.py`; it is not public, because it contains the text of the paper).

### Second test, 451 launches, tested -> corrected

| | Slip filter | Rolling filter | IMM |
|---|---|---|---|
| Lifted while rolling (%) | 45.3 -> 45.3 | 32.9 -> 33.1 | 36.7 -> 37.0 |
| Lifted at all (%) | 88.7 -> 88.8 | 85.1 -> 85.1 | 85.4 -> 85.7 |
| Time to the grasp (s, never = 9) | 4.03 -> 4.02 | 4.40 -> 4.39 | 4.36 -> 4.35 |
| Runs | 1353 | 1353 | 1353 |
| with a changed forecast | 877 | 989 | 610 |
| ... by more than 1 mm | 116 | 127 | 133 |
| ... by more than 10 mm | 103 | 124 | 127 |
| in which the arm moves differently | 271 | 213 | 245 |
| lifted while rolling only with the corrected program | 7 | 10 | 8 |
| lifted while rolling only with the tested program | 7 | 7 | 4 |

| Comparison | Tested programs | Corrected programs |
|---|---|---|
| slip - rolling filter, lifted while rolling (points) | +12.4 [+9.1, +15.8], p = 7.3e-13 | +12.2 [+8.9, +15.5], p = 1.1e-12 |
| slip - rolling filter, lifted at all (points) | +3.5 [+1.7, +5.5], p = 0.00017 | +3.7 [+1.8, +5.7], p = 0.0001 |
| slip - rolling filter, time (s) | -0.37 [-0.49, -0.25] | -0.37 [-0.49, -0.26] |
| slip filter - IMM, lifted while rolling (points) | +8.6 [+5.5, +11.8], p = 9.6e-08 | +8.3 [+5.2, +11.5], p = 2.1e-07 |

### First test, 49 launches, tested -> corrected

| | Slip filter | Rolling filter | IMM |
|---|---|---|---|
| Lifted while rolling (%) | 43.5 -> 42.2 | 34.0 -> 35.4 | 36.1 -> 33.3 |
| Lifted at all (%) | 85.7 -> 84.4 | 76.9 -> 77.6 | 82.3 -> 81.6 |
| Time to the grasp (s, never = 9) | 4.47 -> 4.52 | 4.92 -> 4.88 | 4.68 -> 4.72 |
| Runs | 147 | 147 | 147 |
| with a changed forecast | 105 | 117 | 82 |
| ... by more than 1 mm | 14 | 13 | 13 |
| ... by more than 10 mm | 10 | 13 | 12 |
| in which the arm moves differently | 36 | 32 | 31 |
| lifted while rolling only with the corrected program | 0 | 2 | 1 |
| lifted while rolling only with the tested program | 2 | 0 | 5 |

| Comparison | Tested programs | Corrected programs |
|---|---|---|
| slip - rolling filter, lifted while rolling (points) | +9.5 [-2.0, +21.1], p = 0.079 | +6.8 [-4.8, +18.4], p = 0.16 |
| slip - rolling filter, lifted at all (points) | +8.8 [+2.7, +15.6], p = 0.011 | +6.8 [-0.7, +14.3], p = 0.055 |
| slip - rolling filter, time (s) | -0.45 [-0.90, -0.04] | -0.36 [-0.83, +0.09] |
| slip filter - IMM, lifted while rolling (points) | +7.5 [-2.7, +18.4], p = 0.11 | +8.8 [-1.4, +19.7], p = 0.069 |

KalmanNet and constant velocity do not contain the wrong line; their stored runs stay.

### In the paper
Rule 4 of the design: shares before and after, difference with its interval, number of runs with a changed forecast. One new sentence in the section on catching, and a new paragraph "The catching tests" in the appendix on the program error. The checks after the tests now say "No comparison between the forecasts of filters changes its answer" instead of "between filters". Abstract and conclusion stay: 45.3 against 32.9 %, first test inconclusive; this holds with both programs (45.3 against 33.1 %).
