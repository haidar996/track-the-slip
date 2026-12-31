# Both catching tests and the networks on a filter again, with corrected programs (rules)

Written on 2026-12-31 before the first run, after the user's yes ("go do them all"). This is an analysis on known data. It is no test and confirms nothing. There is still no third catching test.

**Why.** All filter programs contain an error (`known_error_impact_time.md`). All other tests were repeated with corrected programs on 2026-12-30 (`corrected_programs_results.md`). Two parts were missing: the two catching tests and the networks that stand on a filter. Known before this run: a count from the stored detections says that in about 19 % of the 4059 runs of the second catching test some forecast up to 4 s ahead changes. So the effect cannot be neglected without a look.

**What stays.** The locked tests stay as they were evaluated. Their numbers stay in the text, the tables, the figures and the abstract. No locked file is changed, no stored result is overwritten.

**The correction** is one line, compiled from a copy: `if (val(tau) > h) tau = T(h);`. The learned constants of the filters are the published ones.

## A. The two catching tests
- **All** runs are repeated, not only those that are expected to change: 49 launches of the first and 451 of the second test, three noise draws, slip filter, rolling filter and IMM: 441 + 4059 runs. KalmanNet and constant velocity do not contain the wrong line; their stored runs stay.
- Same recordings, noise draws, planner, adapter (fingerprint `bcba4b2d5e73e407`), settings, random numbers, and the same parts of 20 launches. Only the helper process that holds the filter is another one: the corrected filter answers the planner; the tested filter gets the same pictures and the same questions silently, and every difference is counted.
- Statistics: the unchanged programs of both tests.

**Checks before the numbers count**
1. A run in which no answer differs must be identical to the stored run in every number except the computing times. If one is not, the reason is found first, and nothing is evaluated before.
2. No run is missing, no run stopped with an error that the stored run did not have (such runs are counted and named).

**How the result is read**
1. Second test: the primary comparison (slip against rolling filter, lifted while rolling) and the three secondary ones (lifted at all; time to the grasp; against the IMM) by the rules of the test. "The answer does not change" means that every comparison that was confirmed still meets its rule with the same sign.
2. First test: the primary comparison. It was not confirmed. If it meets the rule now, we say so, but it is not called a confirmation.
3. If an answer changes, the paper says so where the test stands, and in the abstract and the conclusion if they contain it.
4. Whatever comes out, the paper gets: shares of the slip and the rolling filter before and after, the difference with its interval, and the number of runs with a changed forecast. The numbers of the locked tests stay the main ones.

## B. Networks on a filter
1. **Real balls** (Table 5 and section 7.6): all networks on the rolling and on the slip filter, both events, few and many hits, three seeds: learned again on the corrected filters with the unchanged programs (`net25.py small`, `net_fair.py`), then the known test hits.
2. **Simulation** (Table 4, section 7.1): the networks learned on B on the rolling and on the slip filter, five cameras, three seeds, and the network on the slip filter with the test for repeated images. Then the launches of the final test: the eight columns of Table 4, the 12 combinations of the claim "adds little", and the 147 development launches of C (59.8 mm).
3. In addition, only to close a gap: the networks for real balls with the tested programs are learned once more, because only their errors had been stored, not their weights. They must repeat the stored errors. Then the weights belong to the published numbers and can be made public.

**Checks before the numbers count**
1. The stored networks on the tested filters, evaluated by the same script, must give the stored errors of the final test (1e-5 mm).
2. Learning with the tested programs, called by the same script, must give the stored errors of every real hit.

**How the result is read**
1. The learning of a network depends on chance: three seeds differ. A change of a mean may come from this and not from the correction. The scatter between the seeds is reported next to it.
2. Comparisons that count, judged by their 95 % interval (better, worse, no clear difference), each with the corrected filters on both sides:
   - real balls, both events, 0.5 s ahead: the slip filter against the network on the rolling filter (few hits, many hits, only the other event); the network on the slip filter against the network on the rolling filter (few, many) and against the slip filter (few, many); 2025 also 1.0 s ahead, slip filter against the network on the rolling filter with many hits; every row of Table 5 with a network against the rolling filter;
   - simulation: slip filter against the network on the rolling filter on C with the realistic camera; the claim "adds little" (whole interval within 4 mm) in the 12 combinations; silent dropouts on C: network on the slip filter against the slip filter, without and with the test for repeated images.
3. For "many hits" the way to learn (all together, or the own event last) is again the one with the smaller mean validation error, for each filter.
4. If a comparison changes its answer, the paper says so at the place where it stands. Everything else is in the result file.

**Order.** The parts A and B run at the same time (three processes). No share, no mean of A is looked at before all runs of A are there and check A1 has passed; the same for B.
