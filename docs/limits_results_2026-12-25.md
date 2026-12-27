# Work on the limits: results (2026-12-25)

Plan and rules: `docs/plan_limits_2026-12-25.md`. The user said yes to parts 1 and 2 ("yes, start the small checks and the extended filter").
Only old data. No locked file was changed, the 242 test hits and the final launches were not used.
Everything here is development, not a locked test.

## Part 1. Small checks

### 1a. How many real wall hits does the filter need? (limit 8)

`experiments/limits_2026-12-25/learning_curve.py`, `logs/limits_curve_table.log`. One match is left out for the test. The filters learn on 10, 20 or 40 random hits of the other matches (3 random draws, 3 starts each).
Error 0.5 s ahead on the 90 old hits:

| Hits for learning | Rolling filter | Slip filter | Difference [95 %] | Slip filter better in |
|---|---|---|---|---|
| 0 (constants of simulator B) | 89.5 | 90.8 | +1.3 [−8.5, +8.0] | 53 of 90 |
| **10** | 78.3 | **68.7** | **−9.6 [−12.3, −7.6]** | 76 of 90 |
| 20 | 76.1 | 67.7 | −8.4 [−11.1, −4.7] | 67 of 90 |
| 40 | 76.1 | 64.0 | −12.1 [−17.8, −5.0] | 66 of 90 |
| about 79 (known before) | 75.3 | 63.1 | −12.2 [−18.5, −4.5] | 72 of 90 |

**Answer: 10 wall hits of the real place are enough for most of the gain.** Constants from the simulator give no gain.
Careful: only 8 matches, all from one event with one kind of floor. The three draws of 10 hits gave 67, 67 and 73 mm.

### 1b. Must the walls be measured by hand? (limit 6, second half)

`walls.py`, `logs/limits_walls_*.log`. The camera is not placed as the filter believes. The filter takes the walls from the places where the balls of *earlier* launches turned back.
75 development-test launches of C, learned on B, error 0.5 s ahead:

| Camera | Case | Rolling | Slip | Difference [95 %] |
|---|---|---|---|---|
| realistic | camera is right | 72.8 | 56.4 | −16.4 [−20.9, −11.6] |
| realistic | 0.5° tilted, nobody knows it | 89.1 | 83.4 | −5.7 [−8.9, −2.5] |
| realistic | 0.5° tilted, walls from 10 launches | 73.6 | **57.6** | −16.0 [−19.9, −12.1] |
| realistic | 2 % too high, nobody knows it | 94.4 | 78.9 | −15.5 [−20.3, −10.3] |
| realistic | 2 % too high, walls from 10 launches | 74.4 | **58.0** | −16.4 [−20.2, −12.6] |
| ideal | 0.5° tilted, nobody knows it | 81.5 | 83.3 | +1.7 [−1.8, +5.2] |
| ideal | 0.5° tilted, walls from 10 launches | 57.2 | **44.5** | −12.7 [−16.6, −8.7] |

**Answer: no. 10 earlier launches are enough** (loss at most 1.6 mm against the right camera).

**The first rule failed and is reported:** with 6 pictures before and after the turn and low speed limits, noise of the realistic camera looked like turns, and 42 % of the turns were more than 20 mm wrong.
The second rule (9 pictures, faster than 0.4 m/s before and 0.2 m/s after the turn) was chosen on 50 *learning* launches of C (0 % more than 20 mm wrong).

### 1c. Is the 95 % limit of the forecast honest? (limit 9)

`coverage.py`, `logs/limits_coverage_table.log`. For each forecast time (0.2, 0.5, 1.0 s) one factor is measured on B. Then the share of errors inside the 95 % limit is counted on the simulators C and D, which were not used for it. Five cameras.

| Filter | Before (C and D) | With one factor per forecast time | With two factors (path hits something or not) |
|---|---|---|---|
| Rolling | 85 to 95 % | 93 to 97 % | 92 to 97 % |
| **Slip** | **80 to 95 %** | **90 to 96 %** | 90 to 96 % |
| IMM | 87 to 97 % | 93 to 98 % | 93 to 98 % |

**Answer: mostly solved.** One simple factor per forecast time brings the slip filter from 80–95 % to 90–96 % (26 of 30 values between 92 and 97 %). It is still a little too sure of itself: with the realistic camera 91 to 94 %.
Two factors bring nothing more. The forecast itself does not change.

### 1d. Must the filter know the kind of ball? (limit 6, first half)

`xkf/table.py ball`, `logs/limits_ball.log`. All constants were learned on B with a solid ball. Then only ONE number, the inertia constant of the ball (0.40 solid, 0.67 hollow), is learned from a few launches of the new ball.
75 launches per case, 10 random draws of the launches for learning, error 0.5 s ahead on the other launches:

| Ball, camera | Rolling filter | Slip, constant of a solid ball | Slip, constant learned from **5 launches** | Slip, true constant | Learned constant (range of the 10 draws) |
|---|---|---|---|---|---|
| hollow, realistic | 93.9 | 86.1 | **65.8** | 65.0 | 0.69 (0.64 to 0.81) |
| hollow, ideal | 67.6 | 62.8 | **47.6** | 46.9 | 0.72 (0.65 to 0.94) |
| solid, realistic | 72.8 | 56.0 | 55.5 | 56.0 | 0.43 (0.40 to 0.50) |
| solid, ideal | 53.7 | 41.8 | 40.4 | 41.8 | 0.48 (0.38 to 0.52) |

**Answer: no. 5 launches of the new ball are enough**, and with a solid ball nothing gets worse.
Careful: simulation only. The other learned numbers (floor, walls) stay the same here, only the ball changes.

**Can a few recordings from the place itself make the limit better?** (`local_limit.py`, `logs/limits_local_limit.log`, idea of conformal prediction, 300 random draws)
Only a little. Slip filter, share of the errors inside the 95 % limit, mean over cameras and forecast times: factor from B alone 92.7 % on C and 93.0 % on D; factor from B and 25 local launches 93.7 and 93.9 %; from 25 local launches alone 94.5 and 94.4 %, but with more scatter (91 to 98 %). With 5 local launches alone it is worse than with B.

## Part 2. Extended filter

Own copy of the filter in `experiments/limits_2026-12-25/xkf/`. Additions, each can be switched on and off:

| Name | For which limit | What it does |
|---|---|---|
| `lam` | 5, balls that never slide | after a bounce, this share of the spin fits to the new speed at once (0 = our filter, 1 = rolling filter) |
| `kap` | 6, ball type | inertia of the ball is learned (0.40 solid, 0.67 hollow) |
| `hop` | 7, hops | the wall throws the spinning ball up; in the air the floor does not act, at the landing its friction acts at once; **the filter knows that the camera sees a ball in the air at a wrong place** (two new states: height and vertical speed) |
| `grip` | 7, impact law | the wall can turn the contact slip around (elastic), not only stop it |
| `bank` | 4, balls that still slide before the wall | three starts side by side (rolls, half, no spin); the pictures decide |
| `freeze` | 4, balls that still slide before the wall | the belief in the three starts does not change any more after the first bounce (added on 25 December, 23:50; section 2g) |

**Checks before the learning** (`xkf/test_xkf.py`):
- Everything off = the locked filter: largest difference 1.5e-11 mm (90 real hits, simulators A, B, C, both filters).
- All 22 derivatives are exact (compared with small steps, largest relative difference 5e-5 at a derivative that is almost zero, else below 4e-6).
- Hollow ball: repeats the stored numbers (62.8 / 46.9 / 46.4 mm).
- Three starts: the same as three separate Python filters (median difference 0.0005 mm).
- Hop, landing and camera view (added at 19:41): the path equals an independent calculation in Python (largest difference 0.3 mm in 15 cases up to 5 m/s, heights within 0.1 mm), the update of a ball in the air equals the textbook formula (4e-12), the online filter equals the fast program (1e-11 mm).
  All 24 derivatives are exact again, and with everything off the copy is still the locked filter (3e-11 mm). All checks: `logs/limits_xkf_checks.log`.

**Found on the way: the learning reacts to rounding.** The *locked* program with a start changed by a factor of 1 + 1e-12 ends at a learning error of 61.54 instead of 61.87 mm. Loss and derivatives of the copy are equal to the locked ones (1e-13 mm).
So a difference below about 1 mm between two learned variants means nothing, and on another computer the learned constants will be a little different. The paper must give the learned constants as files (they are in the repository).

### 2a. Why are the balls that still slide forecast so badly? (limit 4)

Straight measurements on the pictures, without any filter (`xkf/look_sliding.py`, `xkf/clean.py`):

- Most of these 24 balls were just kicked: 4.9 m/s at the start (median; normal hits 2.0), braking 2.6 m/s² (rolling balls: 0.35).
- **5 of the 24 are not free balls:** 3 were pushed on the way to the wall (speed up by 0.13 to 1.6 m/s or a kink of 15 to 18 mm in the path), 2 were touched after the wall. No filter can forecast this. They dominate the average error, and they disturb the learning.
- Rule for a free ball, made before the filters were compared on the groups: the path before the wall is smooth (within 5 mm of a curve of degree 3), the ball never gets more than 0.15 m/s faster, and after the wall there is no kink of more than 15 mm.
  19 of the 24 are free. Of the 6 balls that "get faster" 4 are free. So there is a third learning set, **90 + 23**.

### 2b. The hop and the camera (limit 7)

**A wrong step first, reported because it cost a change of the plan.** A quick measurement of the bounce (curves through the last and the first 0.12 s) seemed to show that slow balls keep 76 % and fast balls only 30 % of their speed.
I had already written a new bounce formula for this. Then I compared it with the careful fits of the night before, which contain the hop: **there the ball leaves the wall with 51 to 54 % of its speed at every speed** (0.6 to 3.7 m/s). The formula was dropped before any result of it was used.

**The reason of the wrong measurement is important itself.** The camera hangs 6.4 m above the middle of the field, the walls are 3 to 5 m away from it. A ball at the height h looks shifted away from the camera by 0.5 to 1.05 times h, so towards the wall. Fast balls hop up to 8 cm high, so the shift is up to 7 cm.
The filter sees this wrong place, too. Test without any new learning (`xkf/look_camera.py`, `logs/limits_xkf_look_camera.log`): the shift is computed from the speed towards the wall (32 % of it goes up) and removed from the pictures. Error 0.5 s ahead:

| Pictures | Slip, 90 normal hits | Rolling, 90 normal hits | Slip, only faster than 1.5 m/s |
|---|---|---|---|
| as the camera sees them | 63.1 | 75.3 | 95.7 |
| **shift removed** | **59.5** | 73.4 | **86.9** |
| removed only for the filter, not for the place that the forecast is compared with | 59.6 | 73.3 | 87.2 |
| removed only for the comparison | 63.0 | 75.4 | 95.4 |
| shift added instead of removed (control) | 68.8 | 83.1 | 109.4 |

So the gain comes from what the filter sees, not from the comparison. The slip filter gains more than the rolling filter. In the extended filter the hop follows from the spin, so nothing has to be told by hand except the place of the camera, which is known from its calibration.

### 2c. Results on real balls

`xkf/table.py real`, `xkf/compare.py`, logs `logs/limits_xkf_real_table.log`, `logs/limits_xkf_compare.log`. All filters learned on the **same 113 old hits** (90 normal + 23 free ones), always without the match that is forecast. 3 starts each.
Error 0.5 s ahead (mm):

| Filter | 90 normal hits | of these, faster than 1.5 m/s (36) | 19 free balls that still slide |
|---|---|---|---|
| Rolling filter | 76.2 | 113.4 | 136.6 |
| Rolling filter + hop | 72.5 | 105.0 | 126.7 |
| Our filter | 69.4 | 106.6 | 147.4 |
| Our filter + three starts (`bank`) | 66.0 | 102.8 | 142.9 |
| Our filter + `hop` | 60.5 | 88.7 | 177.5 |
| **Our filter + `hop` + `bank`** | **56.6** | **80.8** | **126.4** |
| *for comparison, as in the paper (learned on the 90 normal hits): our filter* | *63.1* | *95.7* | *136.0* |
| *as in the paper: rolling filter* | *75.3* | *115.9* | *148.6* |

Extended filter (`hop` + `bank`) on the 90 normal hits:

| Against | Difference [95 %] | Better in |
|---|---|---|
| our filter, as in the paper | **−6.5 [−9.9, −1.5]** | 57 of 90 hits, 7 of 8 matches |
| our filter, learned on the same hits | −12.7 [−18.1, −4.5] | 72 of 90, 8 of 8 |
| rolling filter that also knows the hop | **−15.9 [−22.1, −7.8]** | 74 of 90, 8 of 8 |
| rolling filter, as in the paper | −18.7 [−28.3, −6.7] | 72 of 90, 8 of 8 |

On the 19 free balls that still slide: −9.6 [−33.8, +1.8] against our filter of the paper, and **−0.3 [−17.3, +27.2] against the rolling filter with the hop: no lead.**

The learned hop is 1.3 to 1.45 times the value of the theory (2/7 of the speed towards the wall, for a rolling ball), so about 0.37 to 0.41 of the speed. Measured directly: 0.32. Each landing keeps about 0.6 of the vertical speed.

### 2d. The keep-rule of the plan, addition by addition

Rule: helps in the case it is made for (95 % interval below zero) and costs at most 1 mm in the normal cases.

| Addition | Its case | Effect in its case | Cost in normal cases | Rule |
|---|---|---|---|---|
| `lam` | simulator A, learned there | realistic camera −22.2 [−27.2, −17.2], ideal −19.5 [−23.1, −15.9]; now equal to the rolling filter (53.1 against 52.4, 32.0 against 33.0) | none (section 2f): real balls −0.5 [−1.1, +0.9], B −0.3 [−1.3, +0.7], C +0.6 [−0.7, +1.8] | **met** |
| `kap` | another kind of ball | −20.8 (realistic camera) and −15.6 (ideal) with 5 launches (section 1d) | none (solid ball: not worse) | **met** |
| `hop` | fast balls that hop | faster than 1.5 m/s: **−17.9 [−21.0, −7.1]**; all normal hits −8.9 [−12.4, −2.2] | simulators B and C: −0.2 to −0.9, so no cost | **met** |
| `bank` | balls that still slide before the wall | alone −4.6 [−26.3, +52.3]; together with the hop −51.0 [−79.2, +6.5] | simulators −0.3 to −1.1, so no cost | **NOT met:** 19 hits are too few |

`bank` helps where it was not planned: together with the hop, the normal hits get better by −3.8 [−6.1, −0.7], in 8 of 8 matches. The reason can be that the hop depends on the spin, so a wrong spin at the start costs more than before (`hop` alone is worse on sliding balls).
By the letter of the rule `bank` does not stay. **Proposal:** keep it together with the hop, say openly that this is a choice after seeing the data, and let the new locked test on new matches decide.

### 2e. Does the gain come from the right place?

`xkf/where.py`, `logs/limits_xkf_where.log`. If the model of the hop is right, the gain must be largest when the ball is in the air. Error 0.5 s ahead (mm) by the time of the forecast, 90 normal hits, all learned on the same 113 hits:

| Forecast made | Rolling | Rolling + hop | Ours | Ours + `hop` | **`hop` + `bank`** | Extended against ours [95 %] |
|---|---|---|---|---|---|---|
| more than 0.5 s before the wall | 45.7 | 45.7 | 48.7 | 39.5 | **31.0** | −17.8 [−26.8, −12.2] |
| 0.5 to 0 s before | 68.2 | 68.4 | 65.9 | 65.2 | **62.8** | −3.1 [−6.1, −1.0] |
| **0 to 0.1 s after** | 109.3 | 104.8 | 119.3 | 82.8 | **84.5** | −34.8 [−64.6, +2.6] |
| 0.1 to 0.2 s after | 109.8 | 95.5 | 55.7 | 46.1 | 51.4 | −4.3 [−10.8, +7.1] |
| 0.2 to 0.5 s after | 47.7 | 47.0 | 37.4 | 36.7 | **31.2** | −6.1 [−9.3, −1.1] |

- **Yes.** The hop gains most in the first 0.1 s after the wall. For balls faster than 1.5 m/s it is −88.4 mm [−112.2, −12.9] there, for slower balls nothing (+2.3 [−3.7, +7.2]), as expected: slow balls hardly hop.
- The three starts gain most before the wall, because some of the "normal" balls also slide at the beginning.
- **The bounce itself is still hard to forecast.** When the wall lies between now and the target, the gain is small (−3.1 mm). The bounce differs from hit to hit, and nobody can see this in advance.

### 2f. All additions together

`hop` + `bank` + `lam`, learned in every world separately. Real balls: the same 113 hits as in 2c. Simulators: realistic camera.

| World | Rolling filter | Our filter (paper) | **`hop` + `bank` + `lam`** | Against our filter [95 %] |
|---|---|---|---|---|
| 90 normal real hits | 75.3 | 63.1 | **56.1** (without `lam` 56.6) | −7.0 (without `lam` −6.5) |
| of these, faster than 1.5 m/s | 115.9 | 95.7 | **79.2** | |
| A, balls never slide (75 launches) | 52.4 | 75.3 | **51.7** | −23.6 [−28.3, −18.9] |
| B (75 launches) | 60.6 | 44.6 | 44.3 | −0.3 [−1.3, +0.7] |
| C, learned on B (150 launches) | 71.1 | 52.4 | 53.1 | +0.6 [−0.7, +1.8] |

- One program works in all worlds now. Where balls never slide it is as good as the rolling filter (−0.8 [−2.1, +0.3]), so **limit 5 is solved if the filter learns there**.
- In B and C the additions bring nothing, as expected: those balls hardly hop, and the simulated camera sees the ball at its right place.

### 2g. What did not work, and the solution: the belief must be frozen at the bounce

The user asked for solutions for the points that did not work (26 December, shortly after midnight; work started at 23:40). Programs: `xkf/oracle.py`, `xkf/hand.py`, logs `logs/limits_xkf_oracle.log`, `logs/limits_xkf_hand.log`.

**The reason why the 19 sliding balls had no lead.** At the wall the filter is right: for most of these balls it believes in "no spin" (weight about 0.95). But in the first 0.1 s after the wall it suddenly believes in "half" with 100 %, and 0.2 s later in "no spin" again.
A bounce is never exactly as calculated, and the pictures right after it judge the bounce, not the spin. The start that fits the inexact bounce by accident wins. Forecasts made 0.1 to 0.2 s after the wall had an error of 165 mm (rolling filter 111).

**What I tried, all by hand, nothing learned** (error 0.5 s ahead; rolling filter + hop 126.7 / 72.5):

| Change | 19 sliding balls | 90 normal hits |
|---|---|---|
| as learned (`hop` + `bank`) | 126.4 | 56.6 |
| less spread at the start, less spin noise, more wall friction | 124.9 to 126.4 | 56.5 to 57.2 |
| third start with backspin (dribbled balls), 1.2 / 1.4 | 130.3 / 147.3 | 57.3 / 59.1 |
| evidence counts less everywhere, 3 / 10 / 30 times | 129.1 / 130.0 / 142.2 | 57.0 / 58.7 / 60.1 |
| old evidence is forgotten, 1 / 3 / 10 per second | 121.6 / 121.7 / 120.7 | 56.9 / 56.9 / 56.8 |
| evidence counts less after a bounce, for 0.1 / 0.3 / 1 s | 109.5 / 108.1 / 106.0 | 56.6 / 56.6 / 56.6 |
| **belief frozen at the first bounce** (`freeze`, no extra number) | **103.0** | **56.6** |
| frozen, and fast balls count as kicked (`fast`, one number) | 99.2 to 99.9 | 56.6 to 57.1 |

- Frozen against the rolling filter with the hop: **−23.7 mm [−34.2, −2.4]** on the sliding balls, better in 14 of 19.
- Cost in the simulators without learning again: B +0.9 / −0.1, C +0.2 / +0.6 mm (realistic / ideal camera).
- Checks: with the new options off the program is still the locked filter (3e-11 mm); the frozen belief equals three separate Python filters (median difference 3e-5 mm); all derivatives exact (largest relative difference 1.8e-5).
- The remedy fits to the theory: when a model is not exact, its evidence must count less, otherwise the belief gets too sure (Miller and Dunson 2015, "coarsening", arXiv 1506.06101; read as PDF). Right after a bounce our model is least exact.
- **Careful: this is not proven yet.** I looked at about 25 versions on the same 19 balls, and 11 of them come from one match. So I made an honest test (`xkf/honest.py`, `logs/limits_xkf_honest.log`): for every match the remedy is chosen again without looking at this match, and then used on it.

| 19 sliding balls | Error | Against the rolling filter + hop (126.7) |
|---|---|---|
| belief frozen, chosen with all balls | 103.0 | −23.7 [−34.2, −2.4], better in 14 of 19 |
| **remedy chosen without the match** | **109.4** | **−17.3 [−34.2, +27.0]**, better in 13 of 19 |
| only the 8 balls of the other four matches, frozen | 116.1 (before 131.6) | 124.1 |

  In 7 of 8 matches the same remedy is chosen (frozen), once "0.3 s". The direction is the same in the other matches, but the interval contains zero. **Only new matches can confirm it.**

**A second honest test: simulator C, where the true spin is known** (`xkf/sim_slide.py`, `logs/limits_xkf_sim_slide.log`; 150 development launches, numbers learned on B). 37 of them still slide at the first wall.

| Balls | Camera | Not frozen | Frozen | Difference |
|---|---|---|---|---|
| 37 that slide at the first wall | ideal | 61.3 | 61.8 | +0.6 [−1.9, +3.5] |
| | realistic | 75.3 | 75.1 | −0.3 [−2.2, +1.7] |
| 82 that roll there | ideal | 38.5 | 39.0 | +0.5 [+0.1, +1.0] |
| | realistic | 50.4 | 50.9 | +0.4 [+0.1, +0.8] |

**So the simulator does not confirm the remedy.** This does not speak against the explanation: the bounce of C is close to the law of the filter, so its pictures do not mislead the belief. A real bounce is less exact (hop, scatter of the restitution). But it means that the only evidence for the gain are the 19 real balls.
For this reason I look at no more versions on these 19 balls: every further version makes a lucky result more likely.

### 2h. The filter learned again with the frozen belief

Learned from 23:54 to 00:20 on the same 113 hits (24 runs: 8 matches, 3 starts). Every match is forecast with numbers that were learned without it. Error 0.5 s ahead in mm (`logs/limits_xkf_real_table.log`, `logs/limits_xkf_compare.log`, `logs/limits_xkf_additions.log` (single additions, and the version with λ), `logs/limits_xkf_by_match.log`):

| Filter | 90 normal hits | 36 of them faster than 1.5 m/s | 19 balls that still slide | All 113 |
|---|---|---|---|---|
| Our filter, as in the paper | 63.1 | 95.7 | 136.0 | 75.0 |
| Rolling filter + hop | 72.5 | 105.0 | 126.7 | 81.9 |
| Hop + three starts (section 2c) | 56.6 | 80.8 | 126.4 | 67.9 |
| **Hop + three starts, belief frozen** | **56.3** | **78.5** | **101.9** | **63.5** |

| Frozen version against | 90 normal hits | 19 balls that still slide |
|---|---|---|
| our filter, as in the paper | −6.8 [−11.2, −0.6] | −34.1 [−47.8, −26.5], 5 of 5 matches |
| rolling filter + hop | −16.2 [−23.4, −7.0], 8 of 8 matches | **−24.8 [−31.3, −6.7]**, 14 of 19 balls, 4 of 5 matches |
| the same filter, not frozen | −0.3 [−1.4, +1.2] | −24.5 [−33.9, −8.0], 17 of 19 balls, 5 of 5 matches |
| only the hop, one start | −4.1 [−7.4, +0.1] | −75.6 [−103.9, −16.7], 5 of 5 matches |

- **The three starts now meet the keep-rule** (last row): clear gain on the sliding balls, no cost on the normal hits. Without the frozen belief they missed it.
- **The gain does not come from one match only.** Without the match with 11 of the 19 balls: 131.6 → 108.7 mm (rolling filter + hop 124.1), better in 4 of 4 matches.
- Against us: slow normal hits (below 1.5 m/s) get 1.1 mm worse [+0.2, +2.1].
- **Still not proven:** the remedy was found on the same 19 balls, and in simulator C it brings nothing (2g). The proof is the test on new matches.
- The wall friction `mu_w` stops at its upper limit (1.0) in 21 of 24 runs (without the frozen belief in 15), the spread of the start `s0` at its lower limit (0.02) in 7 (before in 0). Other limits were tried by hand before the belief was frozen: at most 1.5 mm.

**The same with `lam` (24 runs on the real balls, 3 in simulator A, 3 in B; finished 2026-12-26 00:55): `lam` does not stay.**

| Frozen version with `lam` against the frozen version without it, real balls | mm |
|---|---|
| 90 normal hits | 56.3 → 55.4, −1.0 [−2.3, −0.2] |
| 19 balls that still slide | 101.9 → 110.7, **+8.8 [+0.8, +13.0]**, worse in all 5 matches |
| all 113 | 63.5 → 64.3, +0.8 [−1.9, +2.3] |

| Frozen version with `lam` in the simulators, realistic camera | mm |
|---|---|
| A (balls never slide), learned there | 52.4, like the rolling filter (52.4) and like `hop` + `bank` + `lam` (51.7); our filter 75.3 |
| B, learned there | 45.0 against 44.6 of our filter: +0.4 [−0.7, +1.5] |
| C, learned on B | 54.5 against 52.4 of our filter: **+2.0 [+0.5, +3.5]**; rolling filter 71.1 |

The keep-rule allows a cost of 1 mm in normal cases; here it is 2.0 mm in simulator C, and the sliding balls lose a third of their gain. **Final list for real balls: `hop` + three starts + frozen belief.** `lam` stays what it was in section 2d: the remedy for balls that never slide, if the filter is learned there.

### 2i. Can the bounce itself be forecast better? I found no way

Forecasts made in the last 0.5 s before the wall gain little (section 2e). I looked for something that a filter could still learn there (`xkf/bounce.py`, `xkf/wallpos.py`, `xkf/turns.py`; logs `logs/limits_xkf_bounce.log`, `..._wallpos.log`, `..._turns.log`). Numbers of `hop` + `bank`, belief frozen, 90 normal hits, error 0.5 s ahead.
**62.8 mm** = only forecasts made in the last 0.5 s before the wall, so the bounce lies between now and the target (rolling filter + hop 68.4). **56.6 mm** = all forecasts (rolling filter + hop 72.5).

| Idea | Result |
|---|---|
| Every hall has its own restitution: take it from the other hits of the same match | **no:** 62.8 → 64.4 (+1.6 [+0.2, +2.5]). Only 8 % of the spread lies between the matches, the rest is different from hit to hit (standard deviation 0.07) |
| The same for wall friction, floor friction and the hop | no: +0.0, +0.1, +0.2 |
| It depends on the speed | no: correlation 0.11 |
| The perfect restitution for every single hit (known afterwards only) | 62.8 → 53.5. Even then most of the error stays |
| Every wall stands at its own place: median of the turning points of other balls at the same wall | walls differ by up to 3 cm, but normal hits do not gain: 56.6 → 57.3 (+0.7 [−1.8, +2.4]); sliding balls 103.0 → 89.3 (−13.8 [−22.2, +5.9]), not certain |
| Uncertainty of the bounce only where an uncertain restitution can cause it (idea of Payne, Kong and Johnson 2022, arXiv 2202.12729; `xkf/reset.py`, set by hand) | no: +0.2 to +1.8 mm on normal hits, sliding balls 1 to 5 mm better |
| The wall gives way, so fast balls turn deeper | not measurable: +0.2 mm per m/s [−5.9, +1.5] on normal hits |

**Answer:** the restitution is different from hit to hit, and nothing that the filter knows before the hit (hall, wall, speed) explains it. Also with the perfect restitution 53.5 of 62.8 mm would stay, and I do not know the reasons for all of this rest.
So this stays in the paper as a limit, now with measured numbers instead of a guess. We make no claim of a better forecast of the bounce itself.
