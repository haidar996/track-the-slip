# Known error in all filter programs: the time since the impact is not limited (found 2026-12-30)

**Where.** Function `step` in every `slipkf_core.cpp` (also the copies under `experiments/`; `immkf_core.cpp` includes it):
`T tau = (s[a] * sig - g.L) / (s[2 + a] * sig);`

**What is wrong.** `tau` is the distance behind the wall divided by the speed towards the wall. This is right if the ball reached the wall within this step. But a measurement can put the estimate behind the wall. If the speed towards the wall is then almost zero, `tau` becomes seconds, and the ball is shifted along the wall, in rare cases by metres.

**Correction.** Add directly after this line: `if (val(tau) > h) tau = T(h);`

**Not affected.** `estimators/ekf_mu.py` and the other estimators for the planner: they mirror the position and never divide by the speed.

**Effect** (same learned constants, 0.5 s ahead, mm; program `experiments/crossing_time_2026-12-30/crossing_time.py`, log `logs/crossing_time.log`):

| Filter | 2026 tested | 2026 corrected | 2025 tested | 2025 corrected |
|---|---|---|---|---|
| rolling | 84.09 | 83.62 | 94.05 | 93.86 |
| imm | 82.67 | 82.43 | 90.87 | 90.69 |
| forgets | 81.48 | 81.42 | 87.49 | 87.29 |
| constant | 75.55 | 75.15 | 64.86 | 64.49 |
| ours | 74.66 | 74.65 | 65.26 | 65.21 |
| extended | 71.81 | 72.19 | 62.97 | 62.91 |

- Gain of our filter over the rolling filter: 2026 -9.4 [-11.9, -6.7] -> -9.0 [-11.2, -6.6]; 2025 -28.8 [-34.1, -23.8] -> -28.7 [-34.1, -23.5].
- Simulator C, 150 development launches, five cameras: the means change by at most 0.11 mm.
- No comparison between the filters changes its result.

**The tests again with corrected programs** (2026-12-30, analysis; rules `corrected_programs_design.md`, results `corrected_programs_results.md`): 33 comparisons, repeated 58 times (same constants, and constants learned again): no answer changes. Same constants: the means of the locked simulation tests change by at most 0.14 mm. Learned again: all means within 0.7 mm. Slip sweep: the valley stays; its lowest point of 2026 moves from 1.50 to 1.25, and the value at 3.00 in 2025 from 97.1 to 82.9 mm.

**Decisions.** The locked programs stay as they were tested; the paper reports their numbers and describes the error (sections 4.4, 6, 7.2, 7.3, Appendix F). The correction for users is `impact_time.patch`. Repeated on 2026-12-31 (rules `corrected_catching_design.md`, results `corrected_catching_results.md`): the networks that stand on a filter, 3 of 39 comparisons change their answer, all against our filter; both catching tests (4500 runs, finished on 2027-01-01): neither test changes its answer (second: +12.2 points [+8.9, +15.5] instead of +12.4 [+9.1, +15.8]; first: again not confirmed, p = 0.16 instead of 0.079). Two columns of the first test that were never tested lose their clear advantage.
**Why nobody saw it before.** The second program written from the text of the paper uses the same division, and the published filters have no error above 440 mm at any real hit.
