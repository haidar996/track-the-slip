# Locked test on another event, RoboCup 2025: final rules

Written on 2026-12-26, before any match of the test or of the learning part was opened. Program: `experiments/real_ball_2025/test25.py`. Checksums: `docs/real_ball_2025_files.txt`.
The assistant fixed these rules in the autonomous mode (the user asked for work without questions on 2026-12-26). The user has not read them line by line.
Where the reasons come from: `docs/limits_test_design_draft.md`. Everything that is not named here is as in the first real-ball test (`real_ball_test_design.md` and its amendment 1).

## 1. Questions

1. Does our filter also beat the rolling filter on another floor, in another hall, one year earlier?
2. Is the extended filter better than the filter of the paper, on balls that nobody has used for any choice?

## 2. What was seen before the lock

Only the file list (names and sizes) and one match, the smallest file, `2025-07-16_20-12_FRIENDLY_Delft_Mercurians-vs-RoboDragons` (step 0). It is used for nothing else: not for learning, not for the test.
It shows: 7 arrivals at a wall and 5 come back (so there are walls), 70 pictures per second (73 in 2026), camera 5.98 m high and its place is in the file, 4 useful hits, the league's own braking values are in the file. No forecast error was calculated on it.

## 3. Data

- 45 files; without files above 400 MB and without the step-0 match 40 are left. Random order with seed 20261226.
- **Learning matches:** the first of this order until they have 40 useful hits together.
- **Test matches:** the next 20. If they have fewer than 100 useful hits: more, one at a time, until 100 are reached or no match is left.
- A damaged file counts as read, with 0 hits (only if a second download gives the same file).
- "Useful" is the unchanged rule of the first test (`all_hits.py`).
- "Free ball that still slides": not useful only because of its braking before the wall (1 m/s2 or more), and free by the unchanged rule of `clean.py` (kink before the wall at most 5 mm, no gain of speed, kink after at most 15 mm).
- Place of the wall: the median turning place of the useful hits of the learning matches (the same rule gives 12.3 mm in 2026, where 12 mm were used).
- A hit that is stored twice counts once.

## 4. Filters

| Name | Filter | Learned on |
|---|---|---|
| rolling | rolling filter with adaptive friction | useful hits |
| ours | slip filter with adaptive friction, the filter of the paper | useful hits |
| rolling + hop | rolling filter that knows the hop and the camera view | useful hits and free balls that slide or get faster |
| extended | slip filter + hop + camera view + three starts, belief frozen at the first bounce | the same as rolling + hop |

Each of them is learned twice: on the learning matches of 2025, and on the hits of matches 1 to 9 of 2026 ("numbers of 2026"). Three starts each; the one with the smallest learning error counts. All learning hits form one batch, 200 steps.

## 5. Tests

Error of a hit: root mean square of the distance between forecast and later camera position. A forecast that is not a number counts as 1000 mm.
A result is confirmed if the one-sided Wilcoxon test gives p < 0.05 (for the secondary tests after Holm) **and** the whole 95 % interval (bootstrap over whole matches) is below zero.

- **Primary:** ours against rolling, learned on 2025, useful hits, 0.5 s ahead.
- **Secondary (Holm):**
  1. extended against ours, useful hits
  2. extended against rolling + hop, useful hits
  3. ours against rolling, both with the numbers of 2026, useful hits
  4. extended against ours, useful hits faster than 1.5 m/s (only if there are at least 6)
  5. extended against rolling + hop, free balls that still slide (only if at least 15 from at least 5 matches)
- **Also reported, no tests:** 0.2 and 1.0 s ahead, by the time of the forecast, every match, without the match with the most hits, the effect of learning on the new floor, all sliding-ball comparisons.

## 6. Afterwards

One evaluation. The result goes into the paper whatever it shows. No match is added afterwards, and nothing is learned again.
If the primary test fails, the paper says that the gain on real balls was shown on one event only.
Nothing of this test changes the earlier locked results.

## 7. Rehearsal

On old matches of 2026 (`rehearsal.py`, `logs/real_ball_2025_rehearsal.log`): the program finds exactly the 113 old hits with the same camera places; the rule for the matches does what is written here; the step-0 match can be read.
A whole run (learning on matches 1 to 5, evaluation on 6 to 9 of 2026) works from start to end. Its numbers are no result: these matches were used for the design of the filters.
The first try stopped in the statistics, because the rehearsal used the same learned numbers for "2025" and "2026", and the test refuses differences that are all zero. Such a case now counts as p = 1, and the rehearsal uses two different sets.
**Known risk, seen before the lock:** in the rehearsal (27 learning hits, 4 of them slide or get faster) the extended filter is bad on the 15 free sliding balls (236.6 mm, rolling + hop 123.1), in line with the check with few hits. With 40 useful hits this did not happen in three draws. The rule stays at 40; if test 5 fails, the paper says so.
