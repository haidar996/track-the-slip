# Results: the closest idea as a rival, and an uncertain place of the wall (analysis after the tests)

Rules: `docs/path_fit_and_wall_place_design.md`, committed with all programs and learned constants in bb53440 (2026-12-29 12:59) before the first new forecast for a test hit.
**Compared ONCE on 2026-12-29** with `experiments/review_7_2026-12-29/compare.py test` (log `logs/review7_compare_test.log`, numbers `outputs/review_7/compare_test.{json,npz}`). The program refuses a second run. The locked tests stay the main results.

## The four main questions (error 0.5 s ahead, Holm over four)

| Question | 2026 (242 hits) | 2025 (281 hits) |
|---|---|---|
| A: path fit against the published slip filter, after the hit, at least 5 pictures, no second wall | 54.5 / 65.5 mm: **-10.9 [-15.0, -6.7]**, 141 of 208 hits, shown | 38.3 / 48.9 mm: **-10.6 [-12.9, -8.2]**, 168 of 247 hits, shown |
| B: slip filter with sig_p against the published one, all forecasts | 70.6 / 74.7 mm: **-4.1 [-5.2, -3.1]**, 209 of 242 hits, shown | 63.9 / 65.3 mm: -1.4 [-3.8, +1.4], 173 of 279 hits, **not shown** |

**The path fit is more accurate than our filter right after the bounce, at both events.** The place constant is shown at one event only.

## Also asked by the rules
- Path fit against slip + place (after the hit): -0.4 [-2.7, +2.3] / -4.9 [-9.3, -1.0]; against the constant slip -11.9 / -9.1; against the rolling filter -31.2 / -72.1 mm.
- The path fit can make 31 % / 29 % of all scored forecasts (1070 of 3434, 1142 of 3910).
- "Path fit where possible, else the rolling filter", all forecasts: 76.1 / 72.0 mm. Ours: 74.7 / 65.3 mm, difference -1.4 [-4.1, +0.8] / -6.8 [-9.6, -3.9].
- sig_p for the rolling filter: -0.8 [-2.9, +1.1] / -5.7 [-9.0, -2.8]; for the constant slip -4.8 / -1.7 [-3.8, +0.4]. Lead of slip + place over rolling + place: -12.7 [-15.1, -10.2] / -24.5 [-28.3, -20.5]. Slip + place against constant slip + place: -0.2 [-1.1, +0.8] / +0.8 [-0.5, +2.4].
- sig_p in the slip filter at the other times (`logs/review7_place_other_times.log`): 0.2 s ahead -2.7 [-3.2, -2.3] / -1.7 [-2.6, -0.6]; 1.0 s ahead -4.0 [-6.1, -2.1] in 2026, but **+3.2 [+1.2, +5.7] in 2025: worse**. In the paper as a second reason not to recommend it.

## Added after the result (`combine.py`, `logs/review7_combine.log`), exploratory
- Our filter until the fifth picture after the hit, then the path fit, all forecasts: 72.8 / 62.5 mm; against our filter alone -1.8 [-3.1, -0.6] / -2.8 [-4.3, -1.5]; against rolling filter, then path fit -3.3 [-5.3, -1.7] / -9.6 [-11.9, -7.3].
- The lead of the path fit by the time since the hit: 0 to 0.15 s -12.0 / -19.7; 0.15 to 0.30 s -16.8 / -14.6; 0.30 to 0.60 s -0.9 [-2.8, +1.1] / +3.6 [-0.2, +7.8].

## Checks
- `second_program.py` (path fit with scipy, filter from the reproduction written from the paper's text): filters equal within 0.09 mm per hit; path fit 54.5 and 38.1 mm instead of 54.5 and 38.3 (other solver, largest difference of one hit 10.8 mm); same conclusions.
- `same_pictures.py`: the path fit sees the same pictures as the filter in all 1070 forecasts of 2026 and in 1126 of 1142 of 2025; without the 6 hits with extra pictures -10.5 [-12.8, -8.0].
- `paper/check_numbers.py`: 55 new checks; five numbers changed on purpose were all noticed.

## What it means
- The gap comes from the start: the fit begins anew after the hit, our filter carries on the errors of its predicted bounce. An uncertain wall (sig_p) closes the gap in 2026 and about half of it in 2025.
- The learned sig_p (196 and 267 mm, 15 and 37 times the assumed camera noise) is no measurement of the wall: after a bounce the filter takes the place along the normal from the next pictures only. It may also cover hops.
- For a robot: first our filter, from the fifth picture after the hit on the path fit.

## In the paper
Section 7.5 and Table 7, introduction, related work, Table 1, discussion, limits, conclusion. Not in the abstract: the rules ask for it only if the fit is also better than slip + place at both events.
