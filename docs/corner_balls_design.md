# Corner balls: does the filter need the memory of the spin on real balls?

Written on 2026-12-27, before any of these matches was opened. Program: `experiments/corner_balls/batches.py`. The files are read in batches of 3 GB; the authors decide on every batch.

## 1. Question
On real balls that roll to the wall, a learned constant slip is as good as the spin memory. In simulator C the memory wins when a ball meets a second wall while it still slides (57.3 against 89.2 mm). Is this also true for real balls?

## 2. What was seen before
The 52 matches of the two earlier tests: 3 usable corner balls in 1794 arrivals (`experiments/review_2026-12-27/corner_balls.py`, positions only). Of the new matches only names and sizes were seen. The 3 old corner balls are not used in the test.

## 3. Files
- Matches since 2023 that we have not used, files of 100 to 200 MB (most arrivals per GB): 73 files, 10.1 GB. A match that is on the server twice is read once (smaller copy).
- Order: one file (the smallest) of each of the 10 events, then event by event: RoboCup 2026 and 2025 (their constants are known), then the newest first; random inside an event (seed 20261227).
- An event is left out if its first file has at least 5 arrivals but fewer than 2 balls come back, or cannot be read twice.
- One batch = at most 3 GB of internet traffic, broken downloads included.

## 4. Counting (after every batch)
Only positions, no filter, no forecast error. Corner ball = the rules of `corner_balls.py` (first contact at least 0.6 m/s, rolls before it, ball seen, no robot within 20 cm, no goal, both turns within 10 cm of a wall, at most 0.5 s between the contacts) and it still slides at the second wall (slip above 10 % of the speed) with the constants of 2025 and with those of 2026.
After each batch the authors get the count and decide whether to go on. This cannot bias the test, because no error is known.

## 5. Test (draft; it is completed and locked before the first error is computed)
- Filters: ours against the constant slip. Both learn on the ordinary wall hits of the same event (no corner balls), three starts, smallest learning error.
- Primary: corner balls, 0.5 s ahead, forecasts made after the first contact whose target lies after the second contact. Confirmed if the one-sided Wilcoxon test gives p < 0.05 and the 95 % interval (bootstrap over matches) is below zero.
- Needed for a power of 80 %: 12 balls if gain and spread are as in simulator C, 49 if real balls scatter more (gain 25 mm, spread 70 mm). With fewer than 12 balls there is no test, only a table of all balls.
- Second question, same files: ours against rolling on the ordinary hits of the new events.
- Everything is reported, whatever comes out.

## 6. Commands
    python3 -I -B -u experiments/corner_balls/batches.py read TOKEN_FILE >> logs/corner_balls_read.log 2>&1      one batch
    python3 -W ignore -B experiments/corner_balls/batches.py count
TOKEN_FILE: the public share link of the league's log server (from the page "game logs" of the league), only the part after /d/.
