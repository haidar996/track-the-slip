# How much must the ball slide after a bounce?  Sweep of the assumed slip on real balls (analysis after the tests)

Written on 2026-12-29 before the first run. The hits are known; this is an analysis and no test.

**Idea.** Methods that are good on the real balls assume a similar slip right after the bounce, as a multiple of the new speed (away from the wall): our law calculates 1.49 (2026) and 1.75 (2025) for a head-on hit at the median speed, the filter with a constant slip learned 1.43 and 1.88. Methods that are not good assume 0 (rolling filter) or 1.0 (filter that forgets the spin). If this number decides, a filter that is forced to another value must get worse, and the best value must lie near the slip that the images show.

**Method.** Filter with a constant slip (`experiments/review_2026-12-27/constant_slip`, 18 constants). The slip away from the wall is fixed at 0, 0.25, 0.5, ..., 2.5 and 3.0 times the new speed. For every value all other constants are learned again on the learning hits of the same event (90 or 40) with the original program (200 steps, three starts, smallest learning error counts), so that every value gets its best chance.

**Measures**, on the test hits (242 and 281), 0.5 s ahead: mean error over all scored forecasts and over the forecasts after the hit; difference to the filter with the learned constant, 95 % intervals over whole matches. Slip in the images: for every hit 7/2 (1 - speed when it rolls again / speed when it leaves the wall), from the motion law that was fitted to the images without a filter; median and middle half.

**Reported whatever comes out:** all values, both events. If the curve is flat, or if its lowest point is far from the slip in the images, the paper says that this number does not explain the differences between the methods.

## Added on 2026-12-30, before the first learning run had finished (a first start on 2026-12-29 was stopped after 4 minutes; no run had finished, nothing was seen)

**Detail of the learning.** The fixed slip takes no part in the learning steps (its gradient is set to zero), because the program limits the length of the whole gradient.

**How the result is read** (each event for itself; intervals: 95 %, whole matches drawn again, 10 000 times):
1. *The amount decides* if the curve has a valley: at the lowest point the error is clearly smaller than at 0, at 1.0 AND at 3.0 (the interval of each difference lies completely below zero). That 0 and 1.0 are worse is expected from known results. That a slip that is too large is worse, too, is the new and open part.
2. *The valley fits the images* if the interval of the place of the lowest point (drawn again with the matches) overlaps the middle half of the slips in the images: 1.11 to 1.45 (2026), 1.36 to 1.99 (2025).
3. Also reported: all values whose interval of the difference to the filter with the learned constant includes zero ("not clearly worse"), and the same curve for the forecasts after the hit.

**Checks before the numbers count.** The published filter with a learned constant must give its published errors with this program (75.5 and 64.9 mm). At values near the learned constant (1.43 and 1.88) the learning error must be close to the published learning error (60.0 and 71.0 mm); if it is clearly larger, the learning was not good enough and the curve is not used.
