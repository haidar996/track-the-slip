# Test on real balls that still slide before the wall: result (evaluated once, 2026-12-26 13:09)

Rules: `sliding_test_design.md` (commit `3bf6915`, before the run). Log: `logs/real_ball_sliding.log`. 43 free sliding balls from 13 matches of RoboCup 2026 (42 with a forecast 0.5 s ahead). Never evaluate again.

| 0.5 s ahead (mm) | From -> to | Difference | p (Holm) | Result |
|---|---|---|---|---|
| Extended against rolling + hop | 143.7 -> 113.6 | -30.1 [-48.6, -9.5] | 0.004 | **confirmed**, 8 of 13 matches |
| Extended against ours | 134.0 -> 113.6 | -20.4 [-30.9, -9.7] | 0.0002 | **confirmed**, 11 of 13 matches |

What must be said with it:
- The matches are those of the first real-ball test. The test was added after the test on 2025, where only 11 such balls were found. The extended filter had never been run on these balls, but ours and the rolling filter had.
- The filter of the paper alone has no lead on these balls: 138.7 -> 134.0, -4.7 [-9.5, +2.8] (no test).
- 1.0 s ahead the extended filter is not better than rolling + hop (258.3 against 247.9, no test).
- An error of 114 mm is still large. Same event as the learning hits.

**Note of 2027-01-01, after an outside review of the paper.** The word "confirmed" in the table follows the rules of this comparison. The paper now uses it only for locked tests on new data. Here the rules were fixed before the run, but the matches, the errors of two of the filters on these balls and the result on 2025 were already known. The paper therefore calls this comparison an analysis after the tests: both differences meet the decision rule, but this does not confirm them. The numbers are unchanged. With the public programs, a new event can test it.
