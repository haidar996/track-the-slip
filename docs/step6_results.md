# Step 6 results: what happens when the camera or the learning changes?

Written in the night of 2026-12-23 / 24. Development numbers, not the final test.
Learned on **B**, tested on the development-test launches of **C**. Nothing is learned again. Error 0.5 s ahead, in mm. Networks: mean of 3 seeds.
Commands: `experiments/step_13a_robust.py --cond all_real`, `experiments/step_13b_learn_variants.py table`. Outputs: `logs/step6_*.log`.

## 1. The camera is not as the filter believes

### Realistic camera (all_real)

| What is wrong | roll+mu | **slip+mu** | IMM + friction | KalmanNet | GRU | res(roll+mu) | res(slip+mu) | slip+mu − roll+mu, 95 % interval |
|---|---|---|---|---|---|---|---|---|
| as believed | 72.8 | **56.4** | 73.3 | 76.9 | 118.7 | 59.8 | 56.7 | −16.4 [−20.9, −11.6] |
| height +0.5 % | 76.7 | **57.7** | 74.9 | 76.8 | 119.2 | 61.9 | 59.0 | −18.9 [−23.6, −14.0] |
| height +1.0 % | 82.0 | **62.4** | 78.5 | 78.0 | 119.9 | 66.9 | 64.4 | −19.7 [−24.2, −14.7] |
| height +2.0 % | 94.4 | **78.9** | 89.4 | 86.9 | 121.7 | 80.3 | 81.0 | −15.5 [−20.3, −10.3] |
| tilt 0.1° | 74.6 | **57.5** | 74.3 | 79.1 | 118.9 | 61.2 | 58.0 | −17.1 [−20.9, −13.3] |
| tilt 0.25° | 78.1 | **62.9** | 78.2 | 84.9 | 119.6 | 65.2 | 63.4 | −15.1 [−18.9, −11.3] |
| tilt 0.5° | 89.6 | **83.5** | 89.5 | 94.6 | 122.0 | 78.5 | 81.7 | −6.1 [−11.6, +0.4] |
| delay −10 ms | 71.7 | **55.2** | 71.9 | 76.1 | 117.8 | 58.8 | 55.8 | −16.6 [−20.9, −11.8] |
| delay +5 ms | 73.4 | **57.1** | 74.0 | 77.3 | 119.3 | 60.4 | 57.3 | −16.3 [−20.8, −11.4] |
| delay +10 ms | 74.0 | **57.9** | 74.7 | 77.8 | 119.9 | 61.1 | 57.9 | −16.1 [−20.7, −11.2] |
| delay +20 ms | 75.5 | **59.8** | 76.4 | 79.1 | 121.3 | 62.9 | 59.7 | −15.7 [−20.3, −10.7] |
| rate 30 per s | 74.7 | **59.5** | 73.3 | 84.3 | 145.2 | 64.0 | 60.0 | −15.2 [−19.6, −10.5] |
| rate 20 per s | 75.9 | **61.1** | 75.2 | 90.5 | 163.7 | 66.1 | 62.7 | −14.8 [−18.9, −10.4] |
| rate 15 per s | 80.9 | **67.4** | 80.9 | 97.1 | 176.3 | 72.3 | 67.6 | −13.5 [−17.9, −8.6] |
| noise + 5 mm | 74.5 | **58.0** | 74.3 | 78.5 | 128.0 | 61.9 | 58.6 | −16.5 [−20.6, −12.4] |
| noise + 10 mm | 78.7 | **63.8** | 77.8 | 85.3 | 148.4 | 67.6 | 65.3 | −14.9 [−19.0, −10.7] |

- **The slip filter stays ahead of the rolling filter in every case.** Its lead is 13 to 20 mm. Only with a tilt of 0.5° it shrinks to 6 mm, and there the interval includes zero.
- **Height and tilt must be calibrated.** A camera that hangs 2 % too high (6 cm) or is tilted by 0.5° costs the filters 16 to 27 mm. The errors are the same for all methods:
  the wall is not where the filter believes. An error of 0.5 % in height (1.5 cm) or 0.1° costs at most 4 mm.
- **An unknown delay of 20 ms costs only 3 mm**, and fewer pictures cost little: with 30 instead of 60 pictures per second the slip filter loses 3 mm, with 15 pictures 11 mm.
- The GRU and KalmanNet suffer more from fewer pictures than the filters, because they were trained with 60 pictures per second.

### Ideal camera (ideal)

| What is wrong | roll+mu | **slip+mu** | IMM + friction | KalmanNet | GRU | res(roll+mu) | res(slip+mu) | slip+mu − roll+mu, 95 % interval |
|---|---|---|---|---|---|---|---|---|
| as believed | 55.4 | **43.0** | 54.8 | 58.1 | 95.2 | 45.6 | 42.5 | −12.5 [−16.7, −8.2] |
| height +0.5 % | 60.7 | **43.7** | 58.5 | 59.7 | 95.4 | 47.6 | 44.8 | −17.0 [−20.5, −13.5] |
| height +1.0 % | 70.3 | **54.8** | 68.8 | 64.1 | 95.8 | 57.2 | 56.0 | −15.5 [−19.6, −11.2] |
| height +2.0 % | 84.2 | **77.8** | 85.9 | 78.9 | 97.4 | 75.4 | 79.3 | −6.4 [−11.1, −1.8] |
| tilt 0.1° | 58.1 | **45.0** | 57.8 | 62.7 | 95.8 | 47.7 | 44.9 | −13.1 [−16.8, −9.3] |
| tilt 0.25° | 65.6 | **56.2** | 67.0 | 70.7 | 97.3 | 54.9 | 56.0 | −9.3 [−13.5, −5.0] |
| tilt 0.5° | 81.7 | **81.9** | 85.6 | 86.4 | 101.3 | 74.9 | 81.1 | +0.2 [−4.8, +5.4] |
| delay −10 ms | 54.7 | **42.0** | 53.9 | 57.7 | 95.1 | 44.8 | 41.8 | −12.7 [−16.7, −8.6] |
| delay +5 ms | 56.0 | **43.8** | 55.5 | 58.6 | 95.6 | 46.3 | 43.2 | −12.3 [−16.5, −8.0] |
| delay +10 ms | 56.7 | **44.7** | 56.2 | 59.1 | 95.9 | 47.1 | 44.1 | −12.0 [−16.3, −7.6] |
| delay +20 ms | 58.5 | **47.1** | 58.2 | 60.5 | 96.9 | 49.3 | 46.3 | −11.4 [−15.8, −6.9] |
| rate 30 per s | 55.1 | **41.9** | 55.7 | 63.9 | 125.0 | 51.3 | 46.4 | −13.2 [−16.9, −9.5] |
| rate 20 per s | 55.9 | **42.1** | 54.8 | 69.9 | 145.7 | 58.3 | 50.5 | −13.8 [−17.6, −9.9] |
| rate 15 per s | 59.2 | **45.4** | 59.0 | 96.5 | 160.3 | 75.7 | 58.4 | −13.8 [−17.4, −10.1] |
| noise + 5 mm | 100.5 | **59.5** | 104.3 | 94.3 | 101.8 | 97.2 | 62.7 | −41.0 [−46.0, −36.0] |
| noise + 10 mm | 159.9 | **90.1** | 168.1 | 153.8 | 119.6 | 155.6 | 93.7 | −69.8 [−77.6, −61.6] |

- Here the filters learned to trust the camera completely (perfect detections). So every mistake of the camera costs more than with all_real.
- **The lead of the slip filter disappears with a tilt of 0.5°** (+0.2 mm [−4.8, +5.4]) and shrinks to 6 mm when the camera hangs 2 % too high.
- **Unexpected noise hurts the rolling filter most.** 5 mm of noise that the filters don't know about bring `roll+mu` from 55 to 101 mm, but `slip+mu` only from 43 to 60 mm.
- With fewer pictures the networks lose much more than the filters: with 15 pictures per second `res(roll+mu)` goes from 46 to 76 mm, `slip+mu` from 43 to 45 mm.
- For a real robot this means: learn with realistic noise, not with a perfect camera.

## 2. The learning goal, and one set of numbers for all cameras

Learned on B, tested on C, 0.5 s error in mm. Both filters always get the same treatment. (Tests on B: `logs/step6_learn_table.log`.)

### What should the learning aim at?

| Learning goal | ideal: roll+mu | ideal: slip+mu | ideal: difference | all_real: roll+mu | all_real: slip+mu | all_real: difference |
|---|---|---|---|---|---|---|
| **Forecast error at 0.5 s (our goal)** | 55.4 | 43.0 | −12.5 [−16.7, −8.2] | 72.8 | 56.4 | −16.4 [−20.9, −11.6] |
| Forecast error at 0.2 s | 52.8 | 45.2 | −7.5 [−12.1, −2.9] | 70.5 | 57.1 | −13.5 [−18.3, −8.2] |
| Forecast error at 1.0 s | 57.5 | 41.5 | −16.1 [−19.6, −12.5] | 75.0 | 56.5 | −18.5 [−23.0, −13.8] |
| Position error now (no forecast) | 71.4 | 45.2 | −26.2 [−32.8, −19.8] | 71.1 | 56.2 | −14.9 [−20.4, −8.8] |
| Likelihood of the next detection (the usual way) | 57.3 | 54.8 | −2.5 [−9.0, +3.9] | 72.9 | 56.0 | −16.9 [−22.9, −10.6] |

- **With the realistic camera the goal does not matter.** The slip filter is 14 to 19 mm better for every goal.
- With a perfect camera it matters. Tuned in the usual way (likelihood of the next detection), the slip filter is 12 mm worse on C than with our goal, and its lead is not certain any more.
  A likely reason: the next detection is only 17 ms away and perfect. So this goal says almost nothing about the forecast.
- The slip filter also wins when the goal is 0.2 s or 1.0 s. So the choice of 0.5 s does not make the result.

### One set of numbers for all five camera conditions

Here one filter learned with all five conditions mixed (every launch is seen by one random condition):

| Camera condition | own numbers: roll+mu | own numbers: slip+mu | one set: roll+mu | one set: slip+mu | one set: difference |
|---|---|---|---|---|---|
| ideal | 55.4 | 43.0 | 59.9 | 45.4 | −14.5 [−18.3, −10.7] |
| noise | 59.1 | 43.1 | 60.9 | 45.9 | −14.9 [−18.5, −11.4] |
| all_real | 72.8 | 56.4 | 72.5 | 57.4 | −15.1 [−19.1, −10.9] |
| all_plane | 64.3 | 51.4 | 66.3 | 53.3 | −13.0 [−17.3, −8.6] |
| dropout_silent_noisy | 84.2 | 71.5 | 82.5 | 77.5 | −5.0 [−11.4, +1.9] |

- One set of numbers costs the slip filter 1 to 3 mm, with silent dropouts 6 mm.
- The lead over the rolling filter stays (13 to 15 mm). With silent dropouts it is not certain any more.
- So a user who does not know the camera well can learn one set of numbers for everything.

## 3. A camera that repeats old pictures: a small test in front of the filter

With silent dropouts (`dropout_silent_noisy`) the camera sometimes shows the last position again and says that everything is fine. All filters believe it and brake the ball
in their mind. In step 4 only the networks could deal with this. This section shows that a filter needs no network for it.
Command: `experiments/step_13c_repeat_test.py` (`eval`, `choose`, `table`). Logs: `logs/step6_repeat10_*.log`, `logs/step6_repeat_choose.log`.

**The test.** For every new picture the filter asks: does the *old position* explain this picture 10 times better than *my forecast*? If yes, the picture is old. It is ignored, and
the filter only predicts. After a picture that did not agree with the forecast the test is off, until a picture agrees again, because only a filter that was right can judge.

- It needs one number: the noise of the camera. It is measured with a resting ball.
- It is the same for all filters. The filters keep the numbers that they learned with a noisy camera without lost pictures. (Is this fair? See "Learned again" below.)

Silent dropouts, learned on B, 0.5 s error in mm:

| Method | C: without the test | C: with the test | D: without the test | D: with the test | B: without the test | B: with the test | C: difference, 95 % interval |
|---|---|---|---|---|---|---|---|
| Rolling filter `roll+mu` | 84.2 | 62.6 | 70.6 | 50.8 | 74.3 | 54.8 | −21.5 [−32.2, −12.4] |
| IMM + friction | 81.0 | 64.7 | 69.5 | 50.4 | 72.3 | 55.4 | −16.3 [−25.7, −7.7] |
| **Slip filter `slip+mu`** | 71.5 | **48.8** | 66.9 | **45.5** | 65.2 | **41.6** | −22.8 [−34.5, −12.7] |
| Rolling filter + network | 71.0 | 50.9 | 57.5 | 42.6 | 58.9 | 43.6 | −20.0 [−28.1, −12.9] |
| Slip filter + network | 61.5 | 49.4 | 50.2 | 43.6 | 50.7 | 40.8 | −12.1 [−18.4, −6.9] |
| KalmanNet (no test) | 80.5 |  | 60.7 |  | 67.1 |  |  |

- **The test removes most of the damage.** On C the slip filter goes from 71.5 to 48.8 mm. With the same noise and no lost pictures it has 43.1 mm.
- **The slip filter is clearly better than the rolling filter again**: −13.9 mm [−18.4, −8.9] on C and −13.2 [−18.2, −6.9] on B (both with the test). On D −5.3 mm, not certain [−11.6, +2.9].
- **A network on top of the slip filter now brings almost nothing**: it is 0.7 mm worse on C, 0.8 mm better on B and 1.9 mm better on D. So claim C4 also holds with silent dropouts,
  as soon as the filter can recognise old pictures.

**Learned again.** At first I kept the old numbers for all filters. To be fair, I then learned all three filters again *with the test switched on* (two rounds, three starts, the round with the
lowest training error). The slip filter and the rolling filter hardly change. **The IMM gets 2 to 4 mm better**, so the table above is a little unfair to it. Old numbers → learned again:

| With the test, silent dropouts | C | D | B |
|---|---|---|---|
| Rolling filter `roll+mu` | 62.6 → 62.4 | 50.8 → 50.2 | 54.8 → 53.2 |
| IMM + friction | 64.7 → 62.5 | 50.4 → 48.7 | 55.4 → 51.8 |
| **Slip filter `slip+mu`** | 48.8 → **48.6** | 45.5 → **45.7** | 41.6 → **41.6** |
| Slip filter − rolling filter, learned again | −13.8 [−18.2, −9.0] | −4.5 [−11.4, +4.0] | −11.5 [−16.8, −5.1] |
| Slip filter − IMM, learned again | −13.9 [−18.7, −8.9] | −3.0 [−10.1, +5.6] | −10.2 [−15.8, −3.6] |

The result stays the same: clearly better on C and B, not certain on D. The final test reports both versions. (`step_13c_repeat_test.py fair`, `logs/step6_repeat_fair.log`)

What does the test cost when no picture repeats? Without the test → with the test, on C:

| Camera condition | roll+mu | IMM + friction | slip+mu |
|---|---|---|---|
| ideal | 55.4 → 55.4 | 54.8 → 54.8 | 43.0 → 43.0 |
| noise | 59.1 → 59.1 | 57.8 → 58.1 | 43.1 → 43.4 |
| all_real | 72.8 → 76.8 | 73.3 → 77.0 | 56.4 → 60.1 |
| all_plane | 64.3 → 64.3 | 63.2 → 63.2 | 51.4 → 51.4 |

- Ideal and all_plane: nothing. Noise: 0.3 mm or less.
- **all_real: about 4 mm, and almost all of it comes from one single launch** (number 4; its start is the same in B, C and D). The ball starts very slowly (0.1 m/s). The filter does not know its speed yet,
  its forecast is vague, and the test takes all good pictures for old ones (14 → 259 mm). Without this launch the slip filter loses 0.4 mm.
- On the 425 learning and validation launches of B the slip filter fails like this in 2 launches, the rolling filter in none. The mean cost there is 0.4 to 1.0 mm.
- I tried four repairs on the launches of B: a warm-up time, a rule that compares distances, a rule that the picture must not fit the forecast, and a model of the camera with two states.
  Each of them finds fewer old pictures or changes nothing, and none was better on average. So the simple test stays, with this weakness.
- **Advice: use the test only for a camera that can freeze without saying so.** When the camera reports its lost pictures, it is not needed.

How the factor was chosen: my first value was 3, the best one for silent dropouts alone. In all_real it cost too much (C: +6.7 mm). So I chose again on the validation launches of B,
now with the mean over silent dropouts, noise and all_real: 10. With factor 3 the numbers for silent dropouts are almost the same (C: 47.6 instead of 48.8 mm for the slip filter).

## 4. A hollow ball: how well must the filter know the ball?

The slip law of our filter contains the inertia of a **solid** ball. Real balls do not always follow it: RoboCup teams measured that a golf ball loses more speed while it slides
than a solid ball should (`related_work_2026-12-24.md`, section 4). So I gave simulator C a **hollow** ball (inertia 2/3 instead of 2/5 m r²). Launches, friction, restitution and rolling
resistance stay the same. All methods learned on B with solid balls, and nothing is learned again. 74 launches, error 0.5 s ahead in mm.
Command: `experiments/step_13d_hollow_ball.py` (`check`, `make`, `table`, `curve`). Logs: `logs/step6_hollow_*.log`.

| Method | Ideal: solid | Ideal: hollow | all_real: solid | all_real: hollow |
|---|---|---|---|---|
| Rolling filter `roll+mu` | 53.7 | 67.6 | 72.8 | 93.9 |
| IMM + friction | 52.1 | 63.3 | 73.1 | 93.0 |
| KalmanNet | 56.1 | 71.4 | 76.6 | 97.1 |
| Rolling filter + network | 44.2 | 58.0 | 59.7 | 80.9 |
| **Slip filter `slip+mu`** (believes that the ball is solid) | 41.8 | 62.8 | 56.0 | 86.1 |
| Slip filter + network | 41.4 | 62.2 | 56.4 | 85.7 |
| **Slip filter that knows the inertia** | 41.8 | **46.9** | 56.0 | **65.0** |

- **With the wrong inertia the slip filter loses most of its lead.** It is 7.8 mm [2.7, 12.8] better than the rolling filter with the realistic camera, and 4.8 mm with the ideal camera,
  which is not certain [−0.1, 9.6]. The rolling filter with a network is then about 5 mm better than the slip filter.
- **With the right inertia the lead is back, and it is larger than before**: 21 mm (ideal) and 29 mm (all_real). Only this one number was changed. The 16 learned numbers stayed the same.

How exactly must the number be known? The same slip filter with other values (error in mm; bold = the whole 95 % interval is better than `roll+mu`):

| Assumed inertia / (m r²) | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.67 | 0.75 | `roll+mu` |
|---|---|---|---|---|---|---|---|---|---|---|
| Solid ball (0.40), ideal | **49.5** | **44.9** | **41.8** | **40.1** | **39.6** | **40.8** | **43.6** | **47.9** | 53.9 | 53.7 |
| Solid ball (0.40), all_real | **64.6** | **59.3** | **56.0** | **54.8** | **55.5** | **58.1** | **61.7** | **68.0** | 76.0 | 72.8 |
| Hollow ball (0.67), ideal | 69.3 | 66.3 | 62.8 | **59.4** | **55.5** | **52.3** | **49.6** | **46.9** | **46.4** | 67.6 |
| Hollow ball (0.67), all_real | 96.9 | 92.0 | **86.1** | **80.4** | **75.0** | **70.6** | **67.3** | **65.0** | **64.8** | 93.9 |

- An inertia that is 0.1 too small costs about 5 to 9 mm. An inertia that is 0.1 too large costs nothing.
- Why is 0.45 to 0.50 a little better than the true 0.40 for the solid ball? In C the rolling resistance also brakes the spin while the ball slides. In a test launch the solid ball started to
  roll at 0.69 of its speed instead of 0.71, the hollow ball at 0.56 instead of 0.60. Our law ignores this on purpose, because only
  simulator C does it (`step5_results.md`, section 3). It costs about 2 mm. Correcting it now would mean tuning the filter to the simulator of the test.
- **For the paper:** the user of the filter must know if the ball is solid or hollow. This is one number, and it can be measured before (the ball rolls down a slope).
  All balls in our other tests are solid. This belongs in the limitations, with this test as the answer.

(The detections are computed here, not rendered, and the arm in the picture never hides the ball. So the solid ball has slightly other numbers than in step 4.)
