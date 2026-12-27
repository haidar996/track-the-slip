# Result of the locked test on real balls

Evaluated **once**, on 2026-12-25 at 14:41:08, with the locked programs (205 files unchanged). Rules: `real_ball_test_design.md` and `real_ball_test_amendment_1.md`.
Full output: `logs/real_ball_test_result.log`. Reading of the matches: `logs/real_ball_test_read.log`.

## 1. The answer

> **CONFIRMED.** On 242 real wall hits from 20 new matches the slip filter forecasts better than the rolling filter: **84.1 → 74.7 mm, −9.4 mm [−11.9, −6.7]** (−11 %), 0.5 s ahead.
> p = 3.4e-18, better in 174 of 242 hits and in **17 of 17 matches**. All five secondary tests are confirmed, too.

All 20 matches could be read (3.75 GB, none damaged). 655 balls arrived at a wall, 242 hits were useful. 3 matches had no useful hit, so 17 matches count.

## 2. All tests

| Test | Before → after (mm) | Difference, 95 % interval | Better in | p (Holm) | Result |
|---|---|---|---|---|---|
| **Primary:** `slip+mu` against `roll+mu`, 0.5 s | 84.1 → 74.7 | **−9.4 [−11.9, −6.7]** | 174 of 242 hits, 17 of 17 matches | 3.4e-18 (alone) | **confirmed** |
| 1. The same, 0.2 s ahead | 33.8 → 30.9 | −2.9 [−4.1, −1.9] | 157 of 242, 16 of 17 | 4.7e-10 | confirmed |
| 2. `slip` against `roll`, 0.5 s | 83.8 → 74.7 | −9.1 [−11.4, −6.7] | 171 of 242, 16 of 17 | 6.6e-17 | confirmed |
| 3. Only forecasts made after the hit, 0.5 s | 90.1 → 69.8 | **−20.3 [−24.4, −15.7]** | 167 of 215, 16 of 17 | 2.5e-19 | confirmed |
| 4. Motion law without a filter: "slides, then rolls" against "rolls at once" | 3.8 → 1.9 | −1.9 [−2.3, −1.5] | 223 of 242, 17 of 17 | 2.2e-38 | confirmed |
| 5. `slip+mu` against the IMM, 0.5 s | 83.1 → 74.7 | **−8.5 [−11.2, −5.8]** | 171 of 242, 17 of 17 | 1.2e-14 | confirmed |

## 3. All methods (mean error in mm)

| Method | 0.2 s | 0.5 s | 1.0 s | 0.5 s: target before the hit | 0.5 s: hit in between | 0.5 s: after the hit |
|---|---|---|---|---|---|---|
| Rolling filter `roll` | 33.8 | 83.8 | 150.2 | 65.0 | 81.9 | 89.4 |
| Rolling filter + friction `roll+mu` | 33.8 | 84.1 | 150.7 | 64.3 | 82.1 | 90.1 |
| IMM `imm` | 33.5 | 83.1 | 150.5 | 61.4 | 81.9 | 89.2 |
| IMM + friction `imm+mu` | 33.3 | 82.7 | 150.8 | 60.5 | 82.1 | 88.5 |
| Slip filter `slip` | 30.9 | 74.7 | 139.7 | 55.8 | 81.2 | 69.7 |
| **Slip filter + friction `slip+mu`** | **30.9** | **74.7** | **139.6** | **55.3** | **81.1** | **69.8** |
| `roll+mu`, numbers from simulator B | 39.1 | 105.2 | 186.9 | 106.3 | 101.6 | 100.8 |
| `slip+mu`, numbers from simulator B | 44.0 | 105.9 | 183.0 | 80.9 | 104.8 | 112.3 |

- **1.0 s ahead** the slip filter is better as well: −11.1 mm [−15.0, −7.8], 15 of 17 matches. On the old matches this was not clear (−2.4 [−6.7, +0.9]). We had written that we expect no clear difference.
- Without the match with the most hits: −8.6 mm [−11.1, −6.2].
- Slow, medium and fast balls: −9.2, −7.2 and −12.0 mm, each interval below zero.

## 4. What speaks against us (must be in the paper)

1. **No gain when the hit lies between now and the target:** −1.0 mm [−2.5, +0.6]. The gain comes after the hit (−20.3 mm) and before it (−9.0 mm). So on real balls the filter does not forecast *the bounce itself* better.
   It knows better what the ball does *after* the bounce.
2. **The numbers from the simulator do not work on real balls.** With them the slip filter has no lead (105.9 against 105.2 mm), and 0.2 s ahead it is worse (+4.9 mm [+2.1, +7.6]). The filters must learn on the real floor. Here 90 hits were enough.
3. **Adaptive friction brings nothing on real balls** (0.0 mm for the slip filter, +0.3 mm for the rolling filter).
4. The gain is smaller than in the simulator (−11 % here, −26 % on C).
5. The first result on the old matches, before three errors in the data were corrected, was not confirmed (−6.7 mm [−12.1, +2.5]). Both results must be reported.

## 5. Extra checks (not in the locked rules, made after the result)

| Check | Result |
|---|---|
| A second, independent program for the statistics | The same differences, counts and decisions in all six tests |
| **The match as the unit** (sign-flip test over 17 matches), because hits of one match belong together | Primary p = 1.5e-05. All others below 0.0002 |
| **Hits that were left out only because the ball did not roll freely before the hit** (61 hits, 20 % of the clean hits) | **No lead there:** +1.5 mm [−9.7, +16.6], better in 34 of 60 hits. All filters are about twice as bad (150 mm). On the old matches the slip filter had a lead on such hits (−13.0 [−16.2, −4.4]); the new ones do not repeat it |
| Position of the wall in the filter | In 36 % of the hits it is wrong by more than 20 mm. The lead is the same with a right wall (−9.5 mm) and a wrong wall (−9.3 mm) |
| Do filters "stick" to the wall? | In 0.09 % of the pictures (`roll+mu`). Without them the lead is the same (−9.4 mm) |
| Fast program against the online filter | 725 of 726 values agree to 4e-10 mm. One differs by 0.64 mm (`roll+mu`, hit 211, 0.2 s ahead): there the filter holds the ball at the wall with a speed of almost zero, and rounding in the 15th digit changes the result by ±0.5 mm. No effect on any test |
| Speed and position from the tracking program of a RoboCup team (TIGERs, saved in the logs) + our rolling law | 108.0 mm. Our rolling filter 84.1, our slip filter 74.7 mm. Only a hint: their program was not made for this task |

**So the claim must be limited:** it holds for balls that **roll freely before they hit the wall**. For balls that are still sliding from the kick, nothing is shown.

## 6. Limits (from the locked rules)

One kind of ball (golf ball) on the carpets of one event (RoboCup 2026). Learning and test matches come from the same event. The reference is the later camera position (noise about 1 mm), there is no better truth.
No robot catches these balls. The league must be asked before we publish, because the logs state no licence.

## 7. Checksums (SHA-256; the folder `outputs/` is not in git)

```
b7e5c15ceba6752295c478a8cf6ffe847e1805f73f2282321b17bbe01cc3fc3d  outputs/real_ball_test/result.json
fea55c1dd92dfd89e94493e74f825cbea45583040a7a496c30b55a6ab2d3b395  outputs/real_ball_test/result.npz
```

The checksum of every match file is in `outputs/real_ball_test/reading.json`.
