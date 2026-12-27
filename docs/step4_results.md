# Step 4 results: the slip filter against fair opponents

Written in the night of 2026-12-23 / 24. Development numbers, not the final test. Design: `step4_design.md`.
Commands: `experiments/step_11e_evaluate_all.py`, `experiments/step_11g_table.py`. All tables: `logs/step4_table.log`.

Numbers: error 0.5 s ahead in mm. In brackets: difference to `slip+mu` with 95 % interval, **+ means worse than the slip filter**. Networks: mean of 3 seeds.

## 1. Main tables: learned on B, tested on another simulator

**Tested on C** (MuJoCo contacts, 74 scored launches):

| Method | ideal | noise | all_real | all_plane | dropout_silent_noisy |
|---|---|---|---|---|---|
| Constant velocity | 316.9 (+273.9 [+233.2, +315.8]) | 334.4 (+291.3 [+249.5, +334.3]) | 397.5 (+341.1 [+292.2, +391.5]) | 369.4 (+318.0 [+272.0, +365.2]) | 363.9 (+292.4 [+248.3, +337.7]) |
| Rolling filter `roll+mu` | 55.4 (+12.5 [+8.2, +16.7]) | 59.1 (+16.0 [+12.6, +19.3]) | 72.8 (+16.4 [+11.6, +20.9]) | 64.3 (+12.9 [+8.6, +17.0]) | 84.2 (+12.6 [+7.7, +17.7]) |
| IMM, rolling and sliding | 55.8 (+12.8 [+8.5, +16.9]) | 58.9 (+15.8 [+12.5, +19.0]) | 72.6 (+16.2 [+11.1, +20.8]) | 65.2 (+13.8 [+9.1, +18.5]) | 81.8 (+10.3 [+5.1, +15.2]) |
| IMM + friction | 54.8 (+11.8 [+7.4, +16.1]) | 57.8 (+14.7 [+11.3, +18.1]) | 73.3 (+16.9 [+11.4, +22.6]) | 63.2 (+11.8 [+7.8, +15.9]) | 81.0 (+9.5 [+5.4, +13.5]) |
| KalmanNet | 58.1 (+15.1 [+10.7, +19.6]) | 62.9 (+19.8 [+15.8, +24.1]) | 76.9 (+20.5 [+15.1, +26.4]) | 71.2 (+19.8 [+13.9, +26.1]) | 80.5 (+9.0 [+0.5, +16.5]) |
| GRU | 95.2 (+52.3 [+37.6, +69.3]) | 96.9 (+53.8 [+39.4, +70.7]) | 118.7 (+62.4 [+47.5, +79.4]) | 107.7 (+56.3 [+40.9, +74.0]) | 113.4 (+41.9 [+27.1, +58.8]) |
| GRU, 1500 more launches | 86.5 (+43.5 [+29.6, +59.8]) | 87.3 (+44.2 [+30.5, +60.5]) | 104.2 (+47.9 [+33.7, +64.3]) | 96.3 (+45.0 [+30.2, +62.3]) | 98.6 (+27.0 [+11.8, +44.5]) |
| Rolling filter + network, `res(roll+mu)` | 45.6 (+2.6 [−1.0, +6.3]) | 47.9 (+4.8 [+2.3, +7.3]) | 59.8 (+3.4 [−0.6, +7.1]) | 54.3 (+2.9 [−0.5, +6.2]) | 71.0 (−0.6 [−6.4, +5.0]) |
| **Slip filter `slip+mu`** | **43.0** | **43.1** | **56.4** | **51.4** | **71.5** |
| Slip filter + network, `res(slip+mu)` | 42.5 (−0.4 [−1.5, +0.7]) | 44.1 (+1.0 [+0.3, +1.8]) | 56.7 (+0.3 [−0.5, +1.2]) | 52.3 (+0.9 [+0.2, +1.6]) | 61.5 (−10.0 [−17.9, −3.6]) |

**Tested on D** (pooltool, 58 scored launches):

| Method | ideal | noise | all_real | all_plane | dropout_silent_noisy |
|---|---|---|---|---|---|
| Constant velocity | 290.9 (+258.9 [+213.9, +303.1]) | 305.7 (+270.3 [+225.1, +315.0]) | 365.6 (+318.3 [+267.1, +370.1]) | 336.8 (+298.1 [+247.7, +347.8]) | 333.1 (+266.2 [+218.2, +313.7]) |
| Rolling filter `roll+mu` | 40.3 (+8.3 [+5.3, +11.4]) | 45.8 (+10.3 [+7.0, +13.7]) | 57.2 (+9.8 [+6.4, +13.4]) | 49.1 (+10.4 [+6.8, +14.0]) | 70.6 (+3.6 [−0.9, +7.9]) |
| IMM, rolling and sliding | 41.3 (+9.4 [+5.8, +12.8]) | 46.9 (+11.4 [+7.9, +14.9]) | 59.9 (+12.6 [+8.6, +16.7]) | 50.0 (+11.3 [+7.5, +15.0]) | 70.3 (+3.3 [−2.0, +8.3]) |
| IMM + friction | 39.2 (+7.3 [+4.1, +10.4]) | 43.9 (+8.5 [+5.0, +11.8]) | 56.1 (+8.8 [+4.8, +12.8]) | 46.3 (+7.6 [+4.1, +11.2]) | 69.5 (+2.6 [−2.0, +7.2]) |
| KalmanNet | 43.6 (+11.6 [+8.6, +14.7]) | 48.3 (+12.9 [+9.9, +16.0]) | 62.0 (+14.7 [+9.6, +21.0]) | 56.0 (+17.3 [+12.2, +23.4]) | 60.7 (−6.3 [−17.5, +2.7]) |
| GRU | 64.3 (+32.3 [+27.6, +36.9]) | 65.8 (+30.3 [+25.6, +35.1]) | 89.3 (+42.0 [+36.2, +47.9]) | 74.6 (+35.9 [+30.5, +41.6]) | 84.3 (+17.4 [+8.3, +25.4]) |
| GRU, 1500 more launches | 58.2 (+26.2 [+21.9, +30.4]) | 59.5 (+24.0 [+19.6, +28.3]) | 77.0 (+29.7 [+25.1, +34.1]) | 65.4 (+26.7 [+21.7, +31.5]) | 72.3 (+5.3 [−5.0, +14.2]) |
| Rolling filter + network, `res(roll+mu)` | 34.4 (+2.5 [−0.0, +4.9]) | 38.9 (+3.4 [+1.4, +5.6]) | 50.5 (+3.2 [+0.6, +6.0]) | 42.8 (+4.1 [+2.0, +6.4]) | 57.5 (−9.4 [−18.2, −2.0]) |
| **Slip filter `slip+mu`** | **32.0** | **35.4** | **47.3** | **38.7** | **66.9** |
| Slip filter + network, `res(slip+mu)` | 30.7 (−1.3 [−2.4, −0.2]) | 34.1 (−1.3 [−2.2, −0.4]) | 45.4 (−1.9 [−2.8, −1.1]) | 37.6 (−1.1 [−2.1, −0.1]) | 50.2 (−16.7 [−28.2, −8.0]) |

- **Without silent dropouts, the slip filter beats the rolling filter by 12 to 16 mm on C and by 8 to 10 mm on D.** All intervals are clear.
- It also beats the IMM, KalmanNet and the GRU clearly. Only the network on top of the rolling filter comes close (2 to 5 mm behind; the interval excludes zero in 1 of 4 conditions on C
  and in 3 of 4 on D).
- With silent dropouts it still beats the rolling filter on C (13 mm). On D this difference is not certain (4 mm, interval −1 to +8).

![Error of all methods](figures/fig_errors.png)

(Realistic camera, learned on B. Whiskers: 95 % interval of the difference to the slip filter. Constant velocity does not fit into the picture: 398 mm on C, 366 mm on D.)

## 2. The answers to the three questions

**1. Does an older method already solve this?** No. The IMM has a sliding model, but no spin. On C, B and D it is about as good as the best rolling filter, not better.
A likely reason: it can notice that the ball slides, but without the spin it cannot know in which direction the friction pushes the ball.

**2. Can a network learn it without the slip physics?**
- Without any physics: no. The GRU has about 2 times the error of the slip filter (1.9 to 2.3 times, without silent dropouts). With 1500 more launches it is still 1.6 to 2.0 times.
- With the rolling physics and a learned gain (KalmanNet): no. Without silent dropouts it is 3 to 7 mm worse than the plain rolling filter.
- **With the rolling filter and a learned correction: mostly yes.** `res(roll+mu)` finds 70 to 80 % of the gain on C and 60 to 70 % on D.
  When it can learn on the test simulator itself (section 3, C on C), it is as good as the slip filter.

**3. Does learning add something on top of the right physics?**
- Without silent dropouts: very little, between −3 and +1 mm. This supports claim C4.
- **With silent dropouts: yes, 9 to 17 mm.** Then the camera shows the old position again and again and says that everything is fine. The filters believe it.
  The networks have learned to notice it. Then even `res(roll+mu)` is as good as the plain slip filter or better.
- **But this needs no network.** A small test in front of the filter recognises old pictures (`step6_results.md`, section 3). With it the slip filter has 48.8 mm on C instead of 71.5,
  and a network on top changes only −2 to +1 mm. So claim C4 holds in all five camera conditions when the filter has this test.

## 3. Learned and tested on the same simulator

| Learned and tested on | Method | ideal | noise | all_real | all_plane | dropout_silent_noisy |
|---|---|---|---|---|---|---|
| B | `roll+mu` | 46.2 (+14.7 [+11.4, +18.0]) | 50.0 (+16.2 [+13.4, +19.0]) | 60.6 (+16.1 [+12.5, +19.7]) | 53.3 (+16.2 [+12.8, +19.6]) | 74.3 (+9.1 [+4.9, +13.1]) |
| B | IMM + friction | 45.1 (+13.6 [+9.8, +17.7]) | 48.5 (+14.7 [+11.7, +17.7]) | 59.4 (+14.9 [+10.9, +19.2]) | 52.0 (+14.9 [+11.1, +18.8]) | 72.3 (+7.0 [+2.7, +11.1]) |
| B | KalmanNet | 49.1 (+17.6 [+13.9, +21.4]) | 53.8 (+20.0 [+15.9, +24.5]) | 65.0 (+20.4 [+15.3, +26.0]) | 59.4 (+22.3 [+17.0, +28.0]) | 67.1 (+1.8 [−7.4, +10.0]) |
| B | `res(roll+mu)` | 37.3 (+5.8 [+3.0, +8.8]) | 40.0 (+6.2 [+4.3, +8.1]) | 50.8 (+6.2 [+4.2, +8.4]) | 43.2 (+6.1 [+3.8, +8.3]) | 58.9 (−6.3 [−13.7, +0.0]) |
| B | **`slip+mu`** | **31.5** | **33.8** | **44.6** | **37.1** | **65.2** |
| B | `res(slip+mu)` | 30.5 (−1.1 [−2.2, +0.0]) | 33.3 (−0.5 [−1.5, +0.4]) | 43.8 (−0.7 [−1.5, −0.0]) | 36.8 (−0.3 [−1.2, +0.7]) | 50.7 (−14.5 [−23.4, −7.3]) |
| C | `roll+mu` | 51.6 (+14.6 [+10.6, +18.5]) | 55.7 (+16.5 [+13.1, +19.9]) | 67.7 (+16.0 [+10.5, +21.0]) | 60.1 (+15.0 [+11.2, +18.8]) | 77.6 (+6.2 [−1.3, +12.9]) |
| C | IMM + friction | 48.8 (+11.8 [+7.6, +15.9]) | 51.7 (+12.4 [+9.0, +15.6]) | 62.8 (+11.2 [+5.4, +16.0]) | 57.3 (+12.2 [+8.7, +15.7]) | 75.0 (+3.6 [−3.7, +9.9]) |
| C | KalmanNet | 56.4 (+19.4 [+14.9, +24.2]) | 60.7 (+21.4 [+17.4, +25.8]) | 75.7 (+24.1 [+17.7, +31.0]) | 66.1 (+21.0 [+15.6, +27.2]) | 80.6 (+9.2 [−2.2, +19.2]) |
| C | `res(roll+mu)` | 37.8 (+0.8 [−2.4, +4.2]) | 41.3 (+2.1 [−0.3, +4.5]) | 51.6 (−0.1 [−4.6, +3.9]) | 44.9 (−0.2 [−3.0, +2.6]) | 58.5 (−12.9 [−23.2, −4.0]) |
| C | **`slip+mu`** | **37.0** | **39.2** | **51.6** | **45.1** | **71.4** |
| C | `res(slip+mu)` | 34.1 (−2.9 [−4.7, −1.1]) | 37.2 (−2.0 [−3.5, −0.5]) | 48.7 (−2.9 [−4.4, −1.4]) | 42.4 (−2.7 [−4.1, −1.1]) | 62.9 (−8.5 [−14.8, −4.2]) |

## 4. A world without slip: simulator A

| Learned on | Method | ideal | noise | all_real | all_plane | dropout_silent_noisy |
|---|---|---|---|---|---|---|
| A | `roll+mu` | 33.0 (−18.5 [−22.9, −14.0]) | 36.2 (−20.2 [−24.4, −16.1]) | 52.4 (−22.9 [−27.6, −18.2]) | 38.4 (−27.5 [−37.3, −19.8]) | 86.0 (−12.2 [−21.3, −3.4]) |
| A | `roll+mu+E` | 22.9 (−28.6 [−34.3, −23.5]) | 27.4 (−29.0 [−35.4, −23.2]) | 41.4 (−33.9 [−43.0, −25.7]) | 29.3 (−36.6 [−48.0, −27.1]) | 79.5 (−18.7 [−30.4, −7.7]) |
| A | IMM + friction | 32.7 (−18.8 [−23.1, −14.2]) | 36.0 (−20.4 [−24.5, −16.4]) | 52.3 (−23.0 [−27.8, −18.4]) | 38.6 (−27.3 [−36.9, −19.6]) | 81.8 (−16.4 [−24.7, −8.7]) |
| A | KalmanNet | 53.0 (+1.5 [−2.2, +5.2]) | 58.4 (+2.0 [−1.4, +5.5]) | 82.4 (+7.1 [−0.8, +17.2]) | 70.7 (+4.8 [−4.9, +15.9]) | 84.0 (−14.2 [−28.6, −0.6]) |
| A | `res(roll+mu)` | 29.2 (−22.3 [−28.0, −16.0]) | 33.5 (−22.9 [−27.9, −18.1]) | 50.2 (−25.1 [−30.7, −19.8]) | 35.2 (−30.7 [−40.9, −22.3]) | 64.7 (−33.5 [−46.9, −21.8]) |
| A | **`slip+mu`** | **51.5** | **56.4** | **75.3** | **65.9** | **98.2** |
| A | `res(slip+mu)` | 37.7 (−13.8 [−17.4, −10.4]) | 43.7 (−12.6 [−16.6, −8.9]) | 60.4 (−14.9 [−19.6, −10.6]) | 51.0 (−14.9 [−19.4, −10.7]) | 74.1 (−24.1 [−35.1, −14.1]) |
| B | `roll+mu` | 64.6 (−12.7 [−18.6, −6.8]) | 70.3 (−15.1 [−20.8, −9.4]) | 95.9 (−9.7 [−15.5, −4.2]) | 77.2 (−15.0 [−22.0, −8.4]) | 120.9 (−9.7 [−19.8, −1.8]) |
| B | `roll+mu+E` | 58.7 (−18.6 [−28.7, −9.4]) | 63.1 (−22.3 [−32.3, −13.1]) | 88.4 (−17.2 [−27.2, −8.3]) | 70.3 (−21.9 [−33.5, −11.6]) | 111.3 (−19.3 [−31.3, −9.3]) |
| B | IMM + friction | 62.9 (−14.4 [−20.5, −8.2]) | 70.2 (−15.2 [−21.7, −8.8]) | 88.0 (−17.5 [−24.9, −10.5]) | 68.6 (−23.6 [−31.4, −15.4]) | 115.4 (−15.2 [−25.4, −7.4]) |
| B | KalmanNet | 84.8 (+7.5 [+2.1, +12.9]) | 92.7 (+7.4 [+1.7, +13.3]) | 117.2 (+11.6 [+3.3, +20.6]) | 105.0 (+12.8 [+3.8, +22.8]) | 124.3 (−6.4 [−22.1, +8.7]) |
| B | `res(roll+mu)` | 68.8 (−8.5 [−14.7, −2.6]) | 75.4 (−9.9 [−15.1, −5.0]) | 96.9 (−8.6 [−14.9, −3.0]) | 83.5 (−8.7 [−15.8, −2.3]) | 116.6 (−14.0 [−25.5, −4.5]) |
| B | **`slip+mu`** | **77.3** | **85.3** | **105.6** | **92.2** | **130.6** |
| B | `res(slip+mu)` | 71.7 (−5.6 [−6.8, −4.3]) | 80.8 (−4.5 [−5.5, −3.4]) | 101.9 (−3.6 [−4.9, −2.3]) | 88.2 (−4.0 [−5.0, −2.9]) | 119.5 (−11.1 [−19.2, −4.5]) |

- **Where balls never slip, the rolling filter is better.** This is true when it is learned on A, and also when both filters come from B.
- The IMM is as good as the rolling filter here. So it is a safe choice, but it does not win where balls slip.
- What a user can do: record a few launches, learn both filters, keep the better one. 25 launches are enough to see the difference (`step5_results.md`, section 6).

## 5. KalmanNet: why its training was changed

- The old training (December) was limited to 60 epochs. 8 of 30 runs were stopped by this limit and not because they were finished. A reviewer would call this unfair.
- Now: up to 400 epochs, stop after 40 epochs without progress (`step_11i_knet_long.py`). 45 runs (B, C and A, 5 conditions, 3 seeds).
  No run needed the full 400 epochs (longest: 377).
- This became possible with a new program for its loss and gradient (`knet_core.cpp`), about 100 times faster. It gives the same numbers as the old one (difference 1e-13 mm),
  and a repeated December run gives the same result to 3e-14 mm.
- It helps only a little: 77.7 → 76.9 mm on C in all_real. Its place in the table does not change. A 3 times larger or smaller learning rate does not help either.

## 6. What the paper must say honestly

- We must not write "networks cannot learn this". A network that starts from a good rolling filter learns most of it.
- What the physics brings instead: it needs no network, it has 16 numbers with a meaning, it needs fewer launches (`step5_results.md`, section 6), and it moves better to another simulator.
- The plain slip filter has no protection against a camera that repeats old pictures. The test of `step6_results.md`, section 3, gives it this protection, but the test has its own weakness:
  in rare cases it ignores good pictures of a slow ball.
- Both C and D use the same ranges of floor friction, rolling resistance and wall friction as B. The *contact model* is different, the ranges are not.
- D has no arm. Only launches that never come near the arm base are scored there.
- **The detections for D in the tables above are computed, not rendered.** On 2026-12-24 the same launches were rendered as well. The result stays the same:

| D, 58 launches, 0.5 s | `slip+mu` computed → rendered | `roll+mu` computed → rendered | Difference with computed pictures | Difference with rendered pictures |
|---|---|---|---|---|
| ideal | 32.0 → 32.9 | 40.3 → 40.1 | −8.3 [−11.4, −5.3] | −7.2 [−10.5, −4.0] |
| noise | 35.4 → 36.1 | 45.8 → 45.3 | −10.3 [−13.7, −7.0] | −9.1 [−12.4, −5.8] |
| all_real | 47.3 → 47.6 | 57.2 → 56.9 | −9.8 [−13.4, −6.4] | −9.2 [−12.8, −5.8] |
| all_plane | 38.7 → 39.6 | 49.1 → 48.6 | −10.4 [−14.0, −6.8] | −9.1 [−12.7, −5.4] |
| dropout_silent_noisy | 66.9 → 66.9 | 70.6 → 69.5 | −3.6 [−7.9, +0.9] | −2.6 [−7.3, +2.5] |

  The mean of a method changes by at most 1.3 mm. (Centre of the ball: 0.1 pixels apart in the median, 0.4 pixels in 99 % of the pictures.) The gain of the slip filter is about 1 mm smaller with rendered pictures.
  The final test uses rendered pictures. (`logs/step4_compare_d.log`, `logs/step4_eval_B_Dr.log`)

## 7. Computing time

One picture = one update and one forecast 0.5 s ahead. One thread on the laptop of this project (Intel i7-6600U, 2.6 GHz), nothing else running, all_real, 10 launches.
A camera with 60 pictures per second leaves 16 667 µs. Command: `experiments/step_11j_timing.py --n 10`, output: `logs/step4_timing.log`.

| Method | Update (median) | Forecast (median) | Both together, 95 % of the pictures are faster than |
|---|---|---|---|
| Constant velocity (plain numpy) | 98 µs | 6 µs | 144 µs |
| Rolling filter `roll+mu` | 18 µs | 12 µs | 47 µs |
| IMM + friction | 18 µs | 18 µs | 57 µs |
| **Slip filter `slip+mu`** | **18 µs** | **12 µs** | **54 µs** |
| Rolling filter + network, slip filter + network | 320 µs | 54 µs | 514 µs |
| GRU | 247 µs | 59 µs | 395 µs |
| KalmanNet | 2655 µs | 36 µs | 3835 µs |

- **All methods are fast enough.** The slip filter needs no more time than the rolling filter: less than 0.4 % of the time between two pictures.
- The table compares our programs, not the best possible ones: the filters are written in C++ and called from Python, the networks run in PyTorch.

## 8. Is the result luck of the camera noise?

No. The same launches with five other draws of the noise (`experiments/step_11k_noise_draws.py`, `logs/step4_noise_draws.log`). Learned on B, error 0.5 s ahead in mm, `slip+mu` minus `roll+mu`:

| Tested on, camera | Draw used in this document | Five other draws | Mean of all six |
|---|---|---|---|
| **C, all_real (primary test)** | −16.4 [−20.9, −11.6] | −17.4 to −18.5 | −17.7 [−21.6, −13.6] |
| C, noise | −16.0 [−19.3, −12.6] | −15.1 to −16.0 | −15.6 [−19.0, −12.1] |
| C, silent dropouts | −12.6 [−17.7, −7.7] | −9.5 to −13.0 | −11.3 [−14.6, −7.8] |
| B, all_real | −16.1 [−19.7, −12.5] | −15.7 to −17.6 | −16.3 [−19.7, −12.9] |

Every single interval is below zero. The numbers in millimetres depend much less on luck than the catch test (`step7_results.md`, section 6), because every launch is scored at many moments.
So one draw is enough for them in the final test.
