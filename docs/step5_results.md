# Step 5 results: why does the slip filter work?

Written in the night of 2026-12-23 / 24. Development numbers, not the final test.
Filters learned on **B**, tested on the 75 development-test launches of **C** (74 can be scored), if nothing else is said. Error 0.5 s ahead, in mm.
Commands: `experiments/step_12a_explain.py parts|spin|numbers|perfect|restitution`, `experiments/step_12b_one_factor.py`, `experiments/step_13b_learn_variants.py`.
Outputs: `logs/step5_*.log`.

## 1. Where does the gain come from?

All frames are divided into four groups: does the ball slide or roll now, and does it hit a wall or the arm base in the next 0.5 s?

| all_real | Share of frames | roll+mu | slip+mu | Difference, 95 % interval | Share of the gain |
|---|---|---|---|---|---|
| All frames | 100 % | 56.6 | 40.1 | −16.5 [−20.2, −12.4] | 100 % |
| Rolling, no bounce ahead | 69 % | 34.9 | 25.1 | −9.8 [−13.4, −5.5] | 17 % |
| **Sliding, no bounce ahead** | **11 %** | **135.9** | **88.4** | **−47.5 [−59.1, −35.2]** | **54 %** |
| Rolling, bounce ahead | 15 % | 71.8 | 52.9 | −18.9 [−25.6, −11.3] | 10 % |
| Sliding, bounce ahead | 4 % | 142.4 | 107.6 | −34.8 [−48.5, −20.2] | 20 % |

- **The ball slides in only 16 % of the frames, but these frames give 74 % of the gain.** In the ideal camera condition: 17 % of the frames, 72 % of the gain.
- Most of it comes in the first 0.3 s after a bounce: 20 % of the frames, 57 % of the gain (ideal: 77 %).
- The slip filter is also better while the ball rolls, because it starts this phase with the right speed.

![Error by situation](figures/fig_where.png)

(These are means over frames. The tables of step 3 and 4 first take the RMS of every launch. So the numbers differ: 56.6 here, 72.8 there.)

## 2. Does the filter really know the spin?

The camera sees only the position. The spin decides the velocity of the contact point, and this decides the friction. Contact velocity, estimate against truth:

| Ball slides | Frames | Error if we assume rolling | Error of the filter | Explained | Correlation |
|---|---|---|---|---|---|
| ideal, after a bounce | 293 | 1.75 m/s | 0.61 m/s | **88 %** | 0.95 |
| all_real, after a bounce | 293 | 1.75 m/s | 0.72 m/s | **83 %** | 0.93 |
| ideal, after the launch, before any bounce | 33 | 1.36 m/s | 1.15 m/s | 29 % | 0.69 |
| all_real, after the launch, before any bounce | 31 | 1.39 m/s | 1.17 m/s | 30 % | 0.68 |

- **After a bounce the filter knows the spin well**, because a ball that rolled before the bounce has a known spin. This is the idea of the paper, and it is measured here.
- **After the launch it knows little.** Nobody tells it how the ball was thrown. It has to find out from the positions.

## 3. Is it the motion law or the numbers?

Here the law gets the **true** position, velocity and spin from the simulator. No filter, no camera. What remains is the error of the law itself:

| Law and numbers | 0.5 s error |
|---|---|
| Rolling law, true constants of every launch | 62.2 |
| Rolling law, numbers learned on B | 46.2 |
| Slip law, numbers learned on B | 27.5 |
| Slip law, numbers learned on C | 25.6 |
| **Slip law, true constants of every launch** | **16.1** |
| The same + rolling resistance also while the ball slides (this is how C works, not in our filter) | 12.8 |

- **Perfect knowledge of the state does not save the rolling law.** It is still wrong by 46 to 62 mm. This is claim C1: the law is the limit, not the tuning.
- Learning on another simulator costs the slip law only 2 mm (27.5 against 25.6).
- About 16 mm remain with everything known. So the law is not perfect on C, but close. A small effect that only C has (rolling resistance also brakes the
  spin while the ball slides) explains 3 mm of them; in the sliding frames the error falls from 25 to 15 mm. We knew this effect before the filter was written
  and left it out on purpose (step 2, section 4). The rest comes from hops, corners and the restitution of C.

**One bounce as an example** (simulator C). Both laws start from the same true state, 0.05 s before the wall. They use the numbers learned on B and the true rolling resistance of this launch:

![One bounce](figures/fig_bounce.png)

- The real ball loses speed in two steps: at the wall, and then for 0.2 s while it slides. The slip law follows this. The rolling law knows only one step.
- The small stairs in the true speed are little hops: there is friction only while the ball touches the floor.
- **The rolling filter must choose one number for two moments.** A rolling ball that hits a wall head-on at 2 m/s leaves it with 69 % of its speed (restitution learned by `slip+mu`, all_real).
  It slides for 0.24 s, and then it rolls with only 41 %. The rolling filter learned a restitution of 52 %: between the two, and wrong at both moments. (Formula: `paper_method_draft.md`, section 4.1.)
- The launch was not picked by hand. Rule: a wall bounce with no other bounce near it, and the median speed towards the wall (launch 416, 1 of 65 such bounces).

## 4. Which numbers matter?

One learned number of `slip+mu` is changed, the others stay (all_real, 56.4 mm):

| Number | Change | Error changes by |
|---|---|---|
| Floor friction `mu_s` | doubled | **+19.7** |
| Rolling resistance `a0` | doubled / halved | +8.1 / +5.4 |
| Wall restitution `e_wall` | 0.1 lower / 0.1 higher | +8.1 / −1.7 |
| `beta` (restitution falls with speed) | doubled / halved | +6.9 / −2.3 |
| Wall friction `mu_w` | doubled / halved | +1.1 / +2.2 |
| `k` (rolling resistance grows with speed) | doubled / halved | −0.3 / +0.5 |

- **Wall friction does not have to be known.** Any value from 0.1 to 1.0 gives 56 to 60 mm; the best rolling filter has 72.8 mm. Only a wall without friction (0.01) is worse (68.2 mm), and it is still better than rolling.
- **`k` cannot be learned from these data** and does not matter. This explains the "wrong" value of `k` in step 3.
- `beta` was learned on B, where restitution falls with speed. On C it does not. So half the value is better there. This is a real cost of the transfer, about 2 mm.
- **`mu_s` is learned as 0.21 to 0.24. The true median is 0.29 on the training launches (0.25 on the test launches).** With a perfect state the best single value
  for the test launches is 0.30. The filter prefers a smaller value.
  A likely reason: when the spin is uncertain, a careful friction makes smaller mistakes. I did not prove this.

## 5. One physics factor at a time

Simulator B with single factors switched on or off. Launches and all other values stay the same. **Every filter is learned again in every world**, so no filter suffers from numbers of
another world. Error 0.5 s ahead in mm, 75 development-test launches, computed detections. Difference = `slip+mu` − `roll+mu` with 95 % interval (minus = the slip filter is better).
Command: `experiments/step_12b_one_factor.py table ideal` and `table all_real`. Outputs: `logs/step5_factors_table_*.log`.

| Switched on | ideal: `roll+mu` | ideal: `slip+mu` | **ideal: difference** | all_real: `roll+mu` | all_real: `slip+mu` | **all_real: difference** |
|---|---|---|---|---|---|---|
| *The bounce resets the spin* | | ideal | | | all_real | |
| nothing: it rolls, and every bounce resets the spin | 28.5 | 39.9 | +11.4 [+8.9, +14.0] | 44.2 | 58.8 | +14.6 [+11.2, +18.0] |
| slip at the launch | 29.5 | 36.7 | +7.2 [+4.9, +9.5] | 44.5 | 56.4 | +11.9 [+9.0, +15.0] |
| friction at the walls | 30.9 | 40.7 | +9.8 [+4.2, +14.1] | 46.8 | 61.5 | +14.6 [+10.7, +18.5] |
| small effects (speed dependence, tilt) | 26.7 | 38.0 | +11.4 [+8.8, +14.0] | 41.9 | 57.5 | +15.5 [+12.5, +18.6] |
| everything except the spin memory | 28.7 | 37.5 | +8.8 [+6.3, +11.3] | 42.4 | 54.7 | +12.4 [+9.7, +15.2] |
| *The ball keeps its spin in a bounce* | | ideal | | | all_real | |
| **spin memory** | 71.2 | 43.4 | −27.8 [−33.3, −22.1] | 98.0 | 64.8 | −33.2 [−41.4, −24.4] |
| **spin memory**, launch slip, small effects | 63.3 | 36.4 | −26.9 [−32.2, −21.6] | 86.9 | 53.5 | −33.4 [−40.1, −26.7] |
| **spin memory**, wall friction, small effects | 47.4 | 33.1 | −14.3 [−18.7, −8.6] | 65.7 | 49.3 | −16.4 [−22.3, −9.5] |
| **spin memory**, launch slip, wall friction | 45.4 | 29.9 | −15.4 [−18.4, −12.5] | 61.9 | 44.2 | −17.7 [−22.0, −13.4] |
| everything (= simulator B) | 43.5 | 29.6 | −13.9 [−16.8, −11.0] | 60.2 | 43.9 | −16.4 [−20.1, −12.8] |

![One factor at a time](figures/fig_factors.png)

(Blue: the ball keeps its spin in a bounce. Gray: it does not.)

- **One factor decides everything: does the ball keep its spin in a bounce?** In all 5 worlds with this spin memory the slip filter is better, by 14 to 33 mm.
  In all 5 worlds without it the slip filter is worse, by 7 to 16 mm. No interval contains zero.
- **Friction at the walls makes the gain smaller**: it takes a part of the spin away. Without it the gain is 27 to 33 mm, with it 14 to 18 mm.
- **Slip at the launch alone is not a reason to use the slip filter.** A likely reason: the filter does not know how the ball was thrown (section 2).
- The small effects (speed dependence, tilt of the floor) do not matter: with or without them the difference changes by 1.5 mm at most.
- Is the spin memory real? The measured law of table tennis bounces also carries the spin through the impact (Nakashima et al. 2010, `related_work_2026-12-24.md`).
  After a bounce with such a law the spin fits the new velocity only by chance. So a world in which the ball rolls at once after every bounce, like simulator A, is the unusual one.
- Computed or rendered pictures give the same result for B (ideal −13.9 and −14.7 mm, all_real −16.4 and −16.1 mm).

**The same runs also test claim C3: adaptive friction pays off only when the motion law is right.** How much better does a filter get when it adapts the friction?

| Worlds | Rolling filter gets better by | Slip filter gets better by |
|---|---|---|
| The bounce resets the spin (5 worlds): the **rolling** law is right | 8.6 to 16.5 mm | 1.9 to 4.5 mm |
| The ball keeps its spin (5 worlds): the **slip** law is right | 0.4 to 3.9 mm | 4.2 to 10.0 mm |

(Both cameras.) A filter with the wrong law gets little from adapting, whichever law is the wrong one. This was the open question of the first paper plan: there the adaptive friction helped in the matched
simulator and failed in the mismatched one.

## 6. How many launches does the learning need?

Learned on 25, 50 or 100 launches of B (5 random subsets, mean ± standard deviation) or on all 350. all_real, 0.5 s error in mm. Last two columns: 95 % intervals.

**Tested on C:**

| Launches | roll+mu | **slip+mu** | KalmanNet | res(roll+mu) | res(slip+mu) | slip+mu − roll+mu | res(roll+mu) − slip+mu |
|---|---|---|---|---|---|---|---|
| 25 | 77.9 ± 3.9 | **60.4 ± 3.3** | 85.1 ± 0.1 | 72.2 ± 2.7 | 60.5 ± 3.5 | −17.5 [−22.0, −12.7] | +11.8 [+7.6, +15.8] |
| 50 | 73.2 ± 1.6 | **56.9 ± 1.2** | 85.9 ± 3.3 | 66.2 ± 2.0 | 57.3 ± 1.2 | −16.3 [−20.5, −11.7] | +9.3 [+5.4, +12.7] |
| 100 | 73.2 ± 1.4 | **57.7 ± 2.5** | 82.1 ± 1.7 | 64.0 ± 1.5 | 58.8 ± 2.8 | −15.5 [−19.8, −10.7] | +6.3 [+2.5, +9.7] |
| 350 | 72.8 | **56.4** | 76.9 ± 0.5 | 59.8 ± 0.1 | 56.7 ± 0.1 | −16.4 [−20.9, −11.6] | +3.4 [−0.6, +7.1] |

**Tested on B:**

| Launches | roll+mu | **slip+mu** | KalmanNet | res(roll+mu) | res(slip+mu) | slip+mu − roll+mu | res(roll+mu) − slip+mu |
|---|---|---|---|---|---|---|---|
| 25 | 64.5 ± 2.6 | **48.5 ± 1.3** | 75.3 ± 0.2 | 61.6 ± 2.2 | 48.6 ± 1.3 | −16.0 [−19.6, −12.5] | +13.1 [+10.2, +16.0] |
| 50 | 61.8 ± 0.9 | **46.6 ± 1.0** | 73.5 ± 2.7 | 58.3 ± 1.3 | 46.6 ± 1.1 | −15.2 [−18.8, −11.8] | +11.7 [+9.4, +14.0] |
| 100 | 61.8 ± 0.7 | **46.1 ± 0.8** | 68.6 ± 0.8 | 55.6 ± 1.1 | 46.8 ± 1.0 | −15.6 [−19.2, −12.2] | +9.5 [+7.3, +11.7] |
| 350 | 60.6 | **44.6** | 65.0 ± 0.5 | 50.8 ± 0.3 | 43.8 ± 0.2 | −16.1 [−19.7, −12.5] | +6.2 [+4.2, +8.4] |

![Error against the number of training launches](figures/fig_launches.png)

- **The slip filter needs about 50 launches.** More launches bring almost nothing.
- **The network on the rolling filter needs many more.** With 25 launches it is 12 mm behind the slip filter on C, with 350 launches 3 mm. This is what the physics brings.
- KalmanNet learns almost nothing from 25 launches: its best version is close to its start values.
- **25 launches are already enough to see which motion law is right**: the slip filter is 16 to 18 mm better.

## 7. Why does adaptive restitution bring so little?

The filters with `+E` learn the restitution of each launch from its bounces. In step 3 this helped on A, but almost not on B and C. How much *could* it bring?
Here every filter gets the **true** restitution of each launch (scaled to the same mean as the learned value). Learned and tested on the same simulator, 0.5 s:

| Simulator and filter (right motion law) | Camera | One learned value | True value of every launch | Adapted by the filter (`+E`) |
|---|---|---|---|---|
| A, `roll+mu` | ideal | 33.0 | −15.2 [−20.3, −10.7] | −10.1 [−15.0, −5.9] |
| A, `roll+mu` | all_real | 52.4 | −11.6 [−17.0, −6.3] | −11.0 [−18.0, −5.6] |
| B, `slip+mu` | ideal | 31.5 | −6.9 [−10.2, −4.0] | −2.2 [−4.5, −0.3] |
| B, `slip+mu` | all_real | 44.6 | −8.0 [−11.9, −4.7] | −1.5 [−3.0, +0.1] |
| C, `slip+mu` | ideal | 37.0 | −3.1 [−5.4, −1.0] | −0.3 [−0.7, −0.0] |
| C, `slip+mu` | all_real | 51.6 | −2.7 [−5.7, −0.1] | −0.1 [−0.8, +0.4] |

- **On C even perfect knowledge of the restitution would bring only 3 mm.** So there is nothing to win there.
- On B it could bring 7 to 8 mm, and the filter finds 2 of them. So here a better method could still win something.
- The spread of the true restitution is about the same in all three (14 to 17 %). So a smaller spread is not the reason.
- With the rolling law the numbers on B and C are even smaller (`logs/step5_restitution.log`).

## 8. Open points

- **Some launches get worse.** In all_real the slip filter is worse than the best rolling filter in 10 of 74 launches, by more than 5 mm in 5 of them
  (ideal: 13 and 11). The worst one (launch 355, +72 mm) hits a **corner** of the arm base. After a corner hit, less than a millimetre decides the new direction,
  so no filter can forecast it. The next ones are +32 and +22 mm, without a corner.
- The spin after the launch is mostly unknown (section 2). A thrown ball with known release would help. This is outside this paper.
