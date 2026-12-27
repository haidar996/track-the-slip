# Test on real balls that still slide before the wall: rules

Written on 2026-12-26, before the extended filter was run on any of these balls. Program: `experiments/real_ball_2025/sliding.py`.

**Why:** the test on RoboCup 2025 had only 11 free sliding balls, 15 were needed, so its test 5 was not made. It stays "not made".
**Data:** the 20 matches of the first locked real-ball test (RoboCup 2026). Their 242 useful hits are not used here. By the unchanged rule (`clean.py`, as in `test25.py`) they contain 43 free balls that still slide before the wall, from 13 matches. Only this count was made before the rules were written.
**What is known already:** on 61 left-out hits of these matches (free or not) the filter of the paper was compared with the rolling filter: no lead, +1.5 mm [-9.7, +16.6]. The extended filter was never run on them. So the comparison of ours with rolling is no test here, only a description.
**Filters:** the four filters with the numbers learned on the old hits of RoboCup 2026 (matches 1 to 9, 113 hits), files `outputs/real_ball_2025/learned_2026`, made before this idea. Nothing is learned again.
**Tests, 0.5 s ahead, Holm over 2:** (1) extended against rolling + hop; (2) extended against ours. Confirmed if one-sided Wilcoxon p < 0.05 after Holm and the 95 % interval (whole matches drawn) is below zero.
**Also reported, no tests:** 0.2 and 1.0 s, ours against rolling, and the 11 balls of 2025 with the numbers of 2025.
One evaluation. The result goes into the paper whatever it shows, also that this test was added after the test on 2025.
