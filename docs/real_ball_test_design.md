# Rules of the test on real balls

STATUS: LOCKED

**Locked on 2026-12-25, before any of the test matches was read.** The exact time is the time of the git commit that contains this text.
The checksums of all programs, learned numbers and learning data are in `real_ball_test_files.txt`, in the same commit. The programs refuse to read or to evaluate when one of these files or a package version changes.

**Question:** does the slip filter forecast real balls better than the same filter without slip? This answers the biggest objection of the committee ("only simulation").
It is an additional test. The frozen test in simulation (`protocol_v2.md`) stays as it is.

## 1. The primary test

> On real wall hits from new matches, the slip filter with adaptive friction (`slip+mu`) has a smaller error 0.5 s ahead than the rolling filter with adaptive friction (`roll+mu`).
> Both have learned their numbers on the same 90 real hits of the old matches.

- Error of one hit: RMS of the distance between forecast and later camera position over the scored pictures. Scored is every 6th picture, from 0.1 s after the first one, while the ball moves with at least 0.05 m/s (as in the main test).
- Test: difference per hit, one-sided Wilcoxon signed-rank test, α = 0.05, **and** the 95 % bootstrap interval of the mean difference must be below zero. Both must hold. Otherwise the claim is "not confirmed".
- The bootstrap draws whole **matches**, because hits of one match are not independent.
- Expected from the old matches (each match forecast with numbers learned without it): 75.3 → 63.1 mm, −12.2 mm [−18.5, −4.5].

**How likely is it that it is confirmed?** 1000 samples of 20 matches, drawn from the 9 old ones, of which one had no hit (`real_test_rehearsal.py power`):

| True difference | Confirmed |
|---|---|
| as large as in the old matches (−12.2 mm) | 100 % |
| 2/3 as large | 92 % |
| half as large | 36 % |
| 1/3 as large | 16 % |
| none (false alarm) | 2 %; 6 % if the sign of every match is random |

One old match has 36 of the 90 hits and the largest gain (−21.7 mm). Without it the difference is −5.9 mm, but in every match. New matches like these would still confirm the claim (100 %).

## 2. Secondary tests

One family of four with Holm's correction. Confirmed = corrected p below 0.05 **and** the whole 95 % interval below zero.

| # | Comparison | In the old matches |
|---|---|---|
| 1 | `slip+mu` against `roll+mu`, 0.2 s ahead | −2.6 mm [−3.2, −2.0] |
| 2 | `slip` against `roll` (without adaptive friction), 0.5 s ahead | −13.1 mm [−20.6, −4.2] |
| 3 | `slip+mu` against `roll+mu`, 0.5 s ahead, only forecasts made after the hit | −25.8 mm [−38.6, −10.3] |
| 4 | Motion law without any filter, error on unseen pictures: "slides, then rolls" against "rolls at once" (`all_hits.py`) | −1.4 mm [−1.7, −1.1], better in 88 of 90 hits |

## 3. Data

| Part | Matches | Useful hits | Use |
|---|---|---|---|
| Learning | numbers 1 to 9 of a random order (seed 20261225) of the RoboCup 2026 match files up to 400 MB | 90 in 8 matches | the filters learned here, and everything was tried out here |
| **Test** | **numbers 10 to 29 of the same order** (3.75 GB) | about 200 expected | read only after the lock, evaluated once |

- **Rule for more matches:** if the 20 matches give fewer than 100 useful hits, the next matches of the order are read, one at a time, until there are 100. The program decides this from the number of hits alone.
- Reading shows only counts. No error of any method is shown before the evaluation.
- A file that is damaged on the server (two downloads give the same file, and it cannot be read to its end) is not used, and this is reported.
- A hit counts only once, and no hit of the old matches may be in the test (a match could be stored under two names).
- The very first match (TIGERs Mannheim against Ri-one, 3 useful hits) belongs to neither part. It was used to write the programs and for the rehearsal.

**Useful hit** (`all_hits.py`, rules from 2026-12-25, 00:59): the ball is seen in more than 80 % of the pictures from 0.25 s before to 0.5 s after the hit, no robot is within 20 cm, the ball does not fly before the hit (below 4 cm),
it rolls freely (acceleration along its way before the hit between −1.0 and +0.4 m/s²), it does not hit the goal, it turns within 10 cm of the wall, and it comes with at least 0.6 m/s. If two cameras see the hit, the view with more seen pictures counts.

**Recording of a hit** (`real_data.py`, version 2): up to 1.0 s before and 1.0 s after the hit. It is shorter if a robot comes within 20 cm (robots interpolated between their saved positions) or a goal within 10 cm (our filters do not know goals),
if the ball flew before, or if it is lost. The picture times come from the regular clock of the camera, because about 1 % of the times in the logs are wrong.
Every hit is moved so that its wall lies at x = L. There is no arm in the filter (`geometry(L, None)`).

**Truth** = the later camera positions (noise about 1 mm). There is no better truth, and the paper says so.

## 4. Methods

- `roll`, `roll+mu`, `slip`, `slip+mu`: the locked filter program of the main test, without any change. Numbers: `experiments/real_ball/locked_numbers.json`, learned on all 90 old hits with the program and the settings of the main test
  (200 steps, three starts, the start with the smallest learning error counts). Learning errors: 70.4, 70.4, 61.4, 61.4 mm.
- `roll+mu` and `slip+mu` with the numbers from simulator B, and "straight on" (no wall). Only for information.
- If a method gives no number where a forecast is scored, the hit is **not** left out: it counts as 1000 mm for this method.

## 5. Always reported, whatever it shows

- All methods 0.2, 0.5 and 1.0 s ahead, also by match, by speed and by the time of the forecast, and without the match with the most hits.
- **1.0 s ahead we expect no clear difference** (old matches: −2.4 mm [−6.7, +0.9]).
- **Adaptive friction (`+mu`) brought nothing on the old matches** (−0.1 and +0.8 mm).
- **The numbers from simulator B are bad on real balls**, and there the slip filter is not better (90.8 against 89.5 mm). So the numbers must be learned on the real floor.
- How many balls arrived at a wall, how many hits were useful, how many files were damaged.

## 6. What was known before the lock

- The rules of the comparison were written on 2026-12-25 at 01:10, before any filter of ours saw a real ball.
- **The first result on the old matches was not confirmed:** −6.7 mm [−12.1, +2.5]. Then three errors in the data were found and corrected, for all filters alike. The second result is the one in section 1.
  Because the correction came after the first result, the old matches cannot prove the claim. This is why this test exists. The paper shows both results.
- Fixed only now, before the lock: exactly 20 matches (the draft said "about 20 matches or 200 hits"), the rule for more matches, the four secondary tests, the 1000 mm rule, the rules for damaged files and double hits.
- Rehearsal with old matches (`real_test_rehearsal.py`): the test program repeats the known result with 0.0 mm difference, and it agrees with the online filter to 3e-12 mm. The first match went the whole way from the raw file to the result:
  `roll+mu` 67.5, `slip+mu` 55.8 mm. These are only 3 hits, so this proves nothing.

## 7. If something goes wrong

- If a real error in a program is found after the lock, we stop. The error, the correction and both results are reported.
- If the new matches show a new kind of data error, the result with these locked rules stays the main result. A corrected result may stand next to it.
- If the server can no longer be reached, the test is done with the matches that are there. This is decided and written into git before the evaluation.
- No rule and no number is changed because of a result.

## 8. Known limits, to be said in the paper

- One kind of ball (golf ball, solid) on the carpets of one event. The filter assumes a solid ball, which fits here.
- Learning and test matches come from the same event, so the test shows that the filter works in new matches on such a floor, not on every floor.
- Fast balls hop. The camera sees a hop as a shift of up to a few centimetres, and no filter of ours knows hops. This disturbs all filters.
- No robot catches these balls. The test is only about the forecast.
- **Open before publishing:** the league must be asked for permission, because the logs state no licence.

## 9. Commands

| Step | Command (in `experiments/real_ball/`) | Time |
|---|---|---|
| Read the matches | `python3 -I -B real_test.py read TOKEN_FILE MINUTES` | about 25 min at 3 MB/s, 1.7 h at 0.65 MB/s. It can be stopped and started again |
| How far is it? | `python3 -I -B real_test.py state` | seconds |
| Evaluate, once | `python3 -W ignore -B real_test.py evaluate` | about 1 min |
| Is everything unchanged? | `python3 -I -B real_test.py verify` | seconds |

New data: `outputs/real_ball_test/`. Nothing here writes into the folders of the frozen test.
