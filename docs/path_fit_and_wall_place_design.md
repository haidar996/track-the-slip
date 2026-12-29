# Analysis after the tests: the closest idea as a rival, and an uncertain place of the wall

Written on 2026-12-29, before any of these forecasts was made for a TEST hit. The user approved the run ("yeah go"). This is an analysis after the tests: the 523 hits (242 of 2026, 281 of 2025) are known and were used in many comparisons. It cannot confirm anything in the sense of the locked tests, and the results of the locked tests stay the main results.

## Why
Review 7 (`docs/review_7_2026-12-29.md`) found two gaps:
1. The paper names the software of the team TIGERs Mannheim as the closest idea (after a contact with a robot, a path with a sliding and a rolling phase is fitted to the new positions; the ball starts with a share of its old rolling spin), but it does not compare with it.
2. Our filters take the place of the wall as exact, although 36 % of the balls of 2026 turn more than 20 mm away from it. Payne et al. 2022, cited in the paper, treat exactly this case.

## Methods
All constants come only from the learning hits (90 of 2026, 40 of 2025); the same event is tested.
- **Path fit** (`experiments/review_7_2026-12-29/path_fit.py`): the idea of the TIGERs, moved to walls and in its favour: the time of the hit is known from the complete recording; start place and both components of the start velocity are fitted; sliding deceleration, rolling deceleration, loss of slip and spin share are learned for the error 0.5 s ahead (Nelder-Mead, two starts). Four versions (share free; free and smoothed as in the software; learned constant; free but pulled to a learned constant). **For each event the version with the smallest learning error counts.**
- **Place** (`learn_place.py`, `slipkf_core.cpp` in the same folder): at every bounce the filter adds (1 + e)^2 sig_p^2 to the variance of the position along the normal of the wall. sig_p is one more learned constant. Learned with the original program (200 steps, 3 starts, smallest learning error). For the slip filter, the rolling filter and the constant slip.
- Published filters: slip, rolling, constant slip, with their published constants. The program must give the published errors again (difference below 1e-6 mm), otherwise it stops.

## Comparisons (error 0.5 s ahead, RMS per hit, mean over hits; intervals over whole matches as in the locked tests)
Four main questions, corrected with Holm over the four:
- A1, A2 (2026, 2025): **path fit against the published slip filter**, over the forecasts made after the hit with at least 5 pictures of the new motion and without a second wall (the ball stays more than 10 cm away from the side walls until the target). The path fit can do no others. Two-sided Wilcoxon test.
- B1, B2 (2026, 2025): **slip filter with place against the published slip filter**, over all scored forecasts. One-sided Wilcoxon test, as in the locked tests.
A difference counts as shown if the corrected p is below 0.05 and the 95 % interval does not contain zero.

Always reported as well: path fit against the slip filter with place, against the constant slip and against the rolling filter (same forecasts as A); rolling filter with place against the published one; the lead of slip with place over rolling with place; constant slip with place against slip with place; all errors 0.2, 0.5 and 1.0 s ahead; the errors by the time since the hit; how many of all scored forecasts the path fit can serve; and the combination "path fit where it is possible, else the rolling filter" over all forecasts.

## What the paper will say
- In every case: a paragraph on the closest idea with both events, and the numbers of the place constant for both filters.
- Path fit better than the published slip filter at both events: the paper says in the results, the limits and the conclusion that right after a bounce a fit to the new positions with the same idea is more accurate than our filter, and what the filter does that the fit cannot (forecast before the hit, in the first pictures, across a second wall, uncertainty). If it is also better than the slip filter with place at both events, the abstract says it, too.
- Path fit better at one event only: results and limits say so.
- Path fit not better: results say so, with the numbers.
- Place constant better at both events: the paper recommends it, as an extension that was found after the tests, and shows both filters with it. The main numbers stay those of the locked tests. At one event or none: the paper reports the numbers and does not recommend it in general.
- Everything is evaluated once with the program `compare.py test`; before that it is only run on the learning hits. If a real error is found afterwards, the error, the correction and both results are reported.

## Frozen before the test hits are used (2026-12-29)
- All learned constants: `experiments/review_7_2026-12-29/constants.json` (SHA-256 570d5fa0325c49ba5fd2d7dd36db7ddc6977108fcb39e6deee62e4804d40b17f). Logs: `logs/review7_learn_place.log`, `logs/review7_path_fit_2026.log`, `logs/review7_path_fit_2025.log`.
- The learning program finds the published learning errors again (2026: slip 61.4 / 61.5 / 66.0, rolling 70.5 / 70.5 / 70.4 mm; 2025: rolling 98.4 three times, slip 69.4 / 69.4 / 70.4 against 70.6 / 69.5 / 70.5 mm, because that one was learned with another version of the core).
- Path fit: at both events the version `prior` (share pulled to a learned constant) has the smallest learning error (44.4 and 46.9 mm), so it counts.
- Trial of `compare.py` on the learning hits (`logs/review7_compare_learn.log`): the program runs from start to end. Inside the learning data the path fit is better than the published slip filter after the hit (-6.5 and -9.9 mm) and about equal to the slip filter with place (+1.2 and -3.2 mm).
- Checked and left as it is: the learned uncertainty of the speed after a bounce is almost zero; restarts with 0.1 to 0.2 reach the same learning error (57.2 to 57.4 against 57.1 mm; 62.3 against 63.9 mm). The rule (original program, three starts) is not changed because of this.
