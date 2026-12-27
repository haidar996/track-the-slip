# Amendment 1 to protocol v2 (DRAFT)

**Written on 2026-12-25, 00:18, before any result of the final test exists.** (Recording of A at 50 of 500, part 5 not started, no file `outputs/step8/final_*`.)
The locked file `protocol_v2.md` (commit `3c3be2d`) is not changed. The user has decided point 1. Points 2 to 7 are my proposal, not yet accepted.

1. **Decision of the user (00:17):** "I will provide u with a modern planning algorithm so we can compare the filters on it."
   Name, source and version of the algorithm: open. The locked catch test (part 6, test 8) does not start for now.
2. **The primary test and the secondary tests 1 to 7 are not touched.** They measure forecast errors and use no planner.
3. **Test 8, the locked catch test, stays in the protocol** and is run with its locked planner. The catch test with the new planner is an *additional* test. It gets its own p-value, is not part of
   the Holm correction of the 8 tests, and the paper says that it was added after the lock and before the first result.
4. **Same rules as test 8:** the 500 final launches of C, camera `all_real`, three noise draws per launch with the same seeds, the same methods, one attempt per launch, opponent `roll+mu`,
   exact one-sided sign-flip test and 95 % interval. Test launches: those in which perfect knowledge, now with the new planner, lifts a ball that still moves with at least 0.1 m/s.
5. **The settings of the new planner are chosen only on the development launches and only with the artificial estimator** (`step7_design.md`, section 5), never with one of the compared filters.
   They are written down and committed before the first run on a final launch.
6. **The planner gets the same information from every method:** the forecast of the ball at any future time. It may not use its own model of the ball.
7. **The result is reported in any case,** also when the slip filter is not better with the new planner.
