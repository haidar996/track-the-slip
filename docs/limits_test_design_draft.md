# Test on another event: rules (DRAFT)

STATUS: DRAFT, waits for the user's OK. Nothing of the new data has been read, not even one file.
This is part 3 of `docs/plan_limits_2026-12-25.md`. It works on limit 1 (one kind of floor) and is the exam for the extended filter (limits 4 and 7).
All rules that are not named here stay as in the first locked real-ball test (`real_ball_test_design.md`, `real_ball_test_amendment_1.md`).

## 1. Questions

1. Does our filter also beat the rolling filter on **another floor, in another hall, one year earlier**?
2. Is the **extended filter** better than the filter of the paper on balls that nobody has used for any choice?

## 2. Data

- RoboCup 2025, public match files (45 files, 10.0 GB). If its fields had no walls: German Open 2026 (42 files, 10.8 GB).
- **Were there walls in 2025? Yes, by the rules** (read on 26 December, robocup-ssl.github.io/ssl-rules/2025/sslrules.html, section 2.1.2): "separated from the robot area by a 0.1 meters tall black wall", 0.3 m outside the field lines. The same in the rules of 2024. The ball is the same golf ball (0.046 kg, 0.043 m), the floor is "green felt mat or carpet".
- **Step 0, one small file, to be sure:** are there walls, how many pictures per second, is the place of the camera in the file? This match is used for nothing else.
- Random order of all files up to 400 MB (seed 20261226).
- **Learning matches:** the first matches of this order until there are at least **40** useful hits (changed from 20 on 2026-12-26, before any new file was opened, see section 5: the sliding balls need them).
- **Test matches:** the next 20 matches (about 200 hits expected). If they give fewer than 100 useful hits, more matches one at a time, as in the first test.
- Every file is deleted after reading. About 50 MB stay on the disk.

## 3. Methods

| Name | Filter | Learned on |
|---|---|---|
| rolling | rolling filter with adaptive friction, as in the paper | learning matches of the new event |
| ours | slip filter with adaptive friction, as in the paper | the same |
| rolling + hop | rolling filter that knows the hop and the camera view | the same |
| extended | our filter + hop + three starts, **belief frozen at the first bounce** (without `lam`: it costs 2.0 mm in simulator C and 8.8 mm on the sliding balls, section 2h of `limits_results_2026-12-25.md`) | the same |
| all four again | the same filters | the old hits of RoboCup 2026, no learning on the new floor |

Learning hits, as on the old event: `rolling` and `ours` learn on the useful hits only (as in the paper). `rolling + hop` and `extended` learn on the useful hits and the free ones that still slide, both on exactly the same hits.
`rolling + hop` is there to be fair: the extension must win because of the spin, not because only one side knows the camera.

## 4. Tests

- **Primary test:** ours against rolling, both learned on the new event, 0.5 s ahead. The same rule as before: one-sided Wilcoxon p < 0.05 **and** the 95 % interval (whole matches drawn) below zero.
- **Secondary tests (Holm):** (1) extended against ours, (2) extended against rolling + hop, (3) ours against rolling with the numbers of 2026, (4) extended against ours on hits faster than 1.5 m/s, (5) **extended against rolling + hop on free balls that still slide before the wall** (new, 26 December; see 4a).
- **Always reported:** 0.2 and 1.0 s, every match, balls that still slide before the wall (free and not free, rule of `clean.py`), all numbers with and without learning on the new floor.
- One evaluation. The result goes into the paper in any case, also if it is bad.

### 4a. Why the sliding balls get their own test

On the old hits the frozen belief lowers the error of the 19 sliding balls from 126.4 to 101.9 mm (rolling filter + hop 126.7; section 2h). But the remedy was found on the same 19 balls, and 11 of them come from one match.
If the remedy is chosen without looking at the match, the gain is −17.3 mm with an interval of [−34.2, +27.0]. In simulator C freezing brings nothing for balls that slide at the first wall (+0.6 and −0.3 mm). So the old hits cannot prove it, only new matches can.
- These hits do not count for the primary test (they are not "useful" hits), so they cost nothing there.
- They are counted before the evaluation. If there are fewer than 15 from at least 5 matches, test (5) is not made, and the paper says so.
- Idea, not decided: also store kicks in the open field without a wall. There are many more of them, and the filter could learn the start of a kicked ball from them.

## 5. What can go wrong

- The old event had 73 pictures per second and a camera 6.4 m above the middle. Another camera changes the noise and the size of the hop effect. So the place of the camera must be read from every file.
- The extended filter (hop + three starts) has 19 numbers to learn, our filter 15, the rolling filter 10. If it learns badly from so few hits, its gain will be smaller than on the old hits. **Checked before the lock on old hits** (2026-12-26 06:43, `xkf/few.py`, `logs/limits_xkf_few_table.log`; left-out matches, mean of 3 draws, 0.5 s ahead, mm):

  | Useful hits for learning | Extended, useful hits | Ours | Rolling + hop | Extended, 23 sliding balls (each draw) | Rolling + hop |
  |---|---|---|---|---|---|
  | 10 | 62.4 | 68.7 | 75.9 | 129.5 (105/168/116) | 141.3 |
  | 20 | 59.4 | 67.7 | 73.6 | 132.2 (111/119/167) | 121.7 |
  | 40 | 58.0 | 64.0 | 73.7 | 108.2 (105/101/119) | 120.8 |

  On useful hits 10 are enough. On sliding balls one of three draws goes wrong with 10 or 20 hits, none with 40.
- The three starts missed the keep-rule on sliding balls before the belief was frozen; with the frozen belief they meet it on the old hits. The test shows whether this is true for new balls.

## 6. Time

Step 0 a few minutes, learning curve about 30 min, writing and locking the programs about 30 min, reading about 1 h for 20 matches (about 4.4 GB) with the line speed of 2026-12-25, one evaluation a few minutes.
