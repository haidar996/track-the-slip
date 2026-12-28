# Locked test in simulation: the memory of the spin against a learned constant slip

STATUS: LOCKED

Ordered by the first author on 2026-12-29. Rules and program were written by the AI assistant (see the declaration in the paper).
Program: `experiments/constant_slip_test/locked_test.py`. Checksums: `docs/constant_slip_test_files.json`.

## 1. The question

After a bounce our filter lets the ball slide. How much it slides follows from the spin that the ball had **before** the bounce: the filter remembers it.
A simpler idea could do the same: after every bounce the ball slides by a **learned constant** share of its new speed, and the spin before the bounce is not used.
Is the memory better than this constant?

Why a new test:

- The two filters were compared in simulation only on 147 development launches. These launches were used many times during the development.
- On the real balls of our tests the constant is as good as the memory (75.5 against 74.7 mm in 2026, 64.9 against 65.3 mm in 2025), because every ball rolled before it hit the wall.
  So the statement that the memory helps rests on the simulation alone, and until now not on a locked test.

## 2. The launches, and why nobody can know them before

- 500 new launches of simulator C (MuJoCo), the simulator of the main test. Motion, camera and recording: the unchanged programs of the final test (`step_15a_make_final.fresh`, `step_9b_make_truth`, `step_9c_render_truth`).
- All launches follow from one base number. It is **not** chosen by us. It is the first 8 hexadecimal digits of the public random number of **drand** (League of Entropy, default chain),
  **round 6768756, which is published at 2026-12-28 21:35:00 UTC**: <https://api.drand.sh/public/6768756>.
- These rules, the program and all checksums are in the public repository `haidar996/track-the-slip` before that time. The time of the upload is recorded by GitHub, not by us.
  So nobody, the authors included, could know, choose or try the launches when the rules were fixed. Anyone can make the same launches again.
- Camera noise of launch i: seed 6 000 000 000 + i. These seeds were never used before.
- The number of launches is fixed. A launch without a scored forecast is left out for all methods. If a method gives no number in a scored launch, it gets 1000 mm there.
- If the recording stops for a technical reason (battery, power cut), the same command goes on with the same launches.

## 3. The filters

All were learned earlier on the 350 training launches of simulator B with the same program, batches, 200 steps and three starts; the start with the smallest **learning** error is used. Nothing is learned or chosen again.
All have the adaptive friction (+mu), except where the rolling filter without it was better on the validation launches.

| Filter | Constants | After a bounce |
|---|---|---|
| **ours** | 16 | impact of a rigid ball with friction; the slip follows from the spin before the bounce |
| **constant slip** | 18 | speed along the wall times c_t; slip = rho_n (away from the wall) and rho_t (along the wall) times the new speed. All three are learned; the spin before the bounce is not used |
| forgets | 16 | our impact, then the spin is set to zero |
| learned share | 17 | our impact, then the spin is multiplied by a learned number |
| assumed | 16 | the ball is taken to roll before every bounce, then our impact (realistic camera only) |
| rolling | 9 to 12 | the ball rolls at once; the best rolling filter on the validation launches, as in the final test |
| IMM | 17 | two modes, sliding and rolling |

## 4. The tests

Error of a launch: root mean square distance between forecast and truth over the scored forecasts, as in the final test (every 6th image, from 0.1 s after the first detection, while the ball moves with at least 0.05 m/s).

**Better** always means both: one-sided Wilcoxon signed-rank test over the launches with p < 0.05, **and** the 95 % bootstrap interval of the mean difference completely below zero. This is the rule and the program of the final test.

- **Primary test:** realistic camera, 0.5 s ahead: ours against the constant slip.
- **Secondary tests** (Holm over all six), always 0.5 s ahead:
  1. to 4. ours against the constant slip with the other four cameras (ideal, noise, realistic in the plane, silent dropouts);
  5. ours against the filter that forgets the spin, realistic camera;
  6. the mechanism, realistic camera: ours against the constant slip, only over the forecasts for which the ball **still slid at a later bounce**.

Definition for test 6, taken unchanged from the analysis of the development launches (`constant_slip/where.py`): the bounces that matter for a forecast lie between now and the target, or are the last one before now.
The ball slides at a bounce if its lowest point moves with more than 10 % of its speed just before the wall (true motion of the simulator). "Later" means not the first bounce of the launch, so that the slip is left over from an earlier bounce.
The error of a launch is then taken over these forecasts only; launches without such a forecast do not count.

What the development launches showed, and the chance to confirm it with about 485 scored launches (400 random samples each; a smaller true lead is simulated by turning the sign of the difference in a share of the launches):

| Test | Development (147 launches) | same lead | half of it | a third |
|---|---|---|---|---|
| Primary | -8.0 mm [-11.5, -5.1] | 100 % | 99 % | 82 % |
| Ideal camera | -4.8 [-7.0, -2.9] | 100 % | 97 % | 71 % |
| Noise | -6.6 [-9.4, -4.3] | 100 % | 100 % | 84 % |
| Realistic, plane | -5.7 [-8.3, -3.5] | 100 % | 99 % | 75 % |
| Silent dropouts | -6.3 [-9.0, -4.0] | 100 % | 98 % | 76 % |
| Against forgetting | -8.6 [-10.8, -6.3] | 100 % | 100 % | 92 % |
| Slid at a later bounce | -39.4 [-60.1, -21.7], 23 launches | 100 % | 84 % | 44 % |

## 5. Always reported, whatever it shows

- All filters, all five cameras, 0.2, 0.5 and 1.0 s ahead.
- The share of the lead over the rolling filter that is lost with the constant slip and by forgetting the spin, with intervals.
- The comparison in the four classes: no bounce matters; the ball rolled at every bounce that matters; it slid, but only at the first bounce of the launch; it slid at a later bounce.
- Our filter against the rolling filter on the new launches. This repeats the final test; it is not a new claim.

## 6. What the paper will say (fixed now)

- **Primary test confirmed:** the paper says that in simulation the memory is better than a learned constant slip, with the numbers of **this** test. They replace the numbers of the development launches in the abstract and in the conclusion, also if the lead is smaller than before.
- **Not confirmed:** the abstract, the contributions, the section on the memory and the conclusion say that a locked test did not show an advantage of the memory over a learned constant slip, and that what helps is that the ball slides after a bounce, not that the filter remembers the spin.
- **Test 6 not confirmed:** the paper no longer says that the memory is needed when a ball meets a second wall before it rolls again.
- The result on the real balls (no difference) stays in the abstract in every case.

## 7. What this test cannot show

- It uses simulator C only. In simulator D (pooltool) the difference on the development launches was only 1.2 to 2.5 mm and not proven. This test does not change that, and the paper keeps saying it.
- In the small simulated arena (2.5 x 2.5 m) a ball often meets a second wall while it still slides. On a large field this is rare. The test says how much the memory helps **when** this happens, not how often it happens elsewhere.
- It says nothing new about real balls.

## 8. Checks before the lock

- **Development launches:** the program repeats all 31 stored pairs of camera and filter exactly (largest difference 0.0 mm).
- **Rehearsal:** 6 launches of another random number (round 1000000) went through the whole chain, from the random number to the errors. No comparison of filters was shown.
- **Is the list of checksums complete?** `strace` recorded every file that the rehearsal opened: 199 files of the project, 14 of them written by the test itself, 171 in the lists. The other 14 are Python's own compiled copies (`__pycache__`) of programs that are in the lists.
- The 1021 files of the final test and all package versions are checked as well; they have not changed since 2026-12-24.

## 9. Order of the work

1. Rules, program and checksums into the public repository.
2. After the random number is published: `locked_test.py run test` (about 100 minutes), `errors test`, `table test`.
3. The evaluation is done **once**, after all 500 recordings exist. No result is looked at before.
4. If a real error in the code is found after the lock, we stop. The error, the correction and both results are reported.
5. The result is reported in the paper and in the public repository, whatever it shows. There is no second test of this question in simulator C.
