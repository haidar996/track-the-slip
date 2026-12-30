# The locked launches and the learning again, with corrected programs (rules)

Written on 2026-12-30 before the first run, after the user's yes. This is an analysis on known data. It is no test and confirms nothing.

**Why.** All filter programs contain an error (`known_error_impact_time.md`). With the same constants, the correction changes the means on the real balls by at most 0.5 mm and on 150 development launches by at most 0.11 mm. Two questions are open. (a) What happens on the launches of the locked tests in simulation? (b) The constants were learned with the wrong programs. Does the learning find other constants with the corrected ones, and does this change a conclusion?

**What stays.** The locked tests stay as they were evaluated. Their numbers stay in the text, the tables, the figures and the abstract. No locked file is changed, no stored result is overwritten.

**The correction** is one line, compiled from a copy: `if (val(tau) > h) tau = T(h);`. Launches, camera noise, hits, learning steps, starts, choice of the start (smallest learning error) and statistics are the unchanged code of the published results.

## Runs
A. The published constants with corrected programs
1. Final test: all filters of the paper on all pairs of simulators (learned on B, tested on C, B, D, A; C on C; A on A) and all five cameras.
2. Test of the constant slip: all filters, five cameras, and the classes of bounces.
3. Real balls, the forecasts after the hit that the path fit can make: our filter against the path fit, and each filter until the fifth picture with the path fit from then on. (All other real-ball comparisons with the published constants are done: `known_error_impact_time.md`.)

B. Constants learned again with corrected programs, three starts each
1. Real balls, both events: rolling, IMM, forgets, constant, ours, extended.
2. Simulator B, realistic camera: rolling, IMM, forgets, constant, ours.
3. The 12 fixed values of the slip, both events.

Then, once and all together: the real test hits (B1, B3) and the launches of the two locked tests on C with the realistic camera (B2).

## Checks before the numbers count
- The original programs, called by the same script, must give the stored errors (final test: 1e-5 mm, because its file is rounded; all others 1e-6 mm).
- Learning with the original program, called by the same script, must give the stored constants (one start of each filter).

## How the result is read
1. Every comparison is judged by the rule that the paper uses for it. "Nothing changes" means: every comparison that met its rule still meets it with the same sign, and every comparison without a clear difference still has none.
2. The comparisons that count:
   - final test: ours against the rolling filter on C (primary, realistic camera), the four other cameras, against KalmanNet, on B and on D (Holm over these seven; the eighth, the catching test, cannot be repeated here);
   - test of the constant slip: the primary and the six secondary comparisons;
   - real balls, both events: each filter against the rolling filter; ours against IMM, forgets and constant; after the hit the path fit against ours;
   - sweep, both events: the two reading rules of `slip_sweep_design.md`.
3. If one of them changes its answer, the paper says so at the place where this comparison stands, and in the abstract if the abstract contains it.
4. The paper gets the result whatever comes out: the largest change of a mean and the numbers of the main comparisons. Everything else is in the result file.

**Not part of this run:** the catching tests (closed loop, many hours) and learning the networks again that stand on a filter. KalmanNet and the GRU forecaster do not contain the wrong line. The path fit does not contain it either.
