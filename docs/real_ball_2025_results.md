# Locked test on RoboCup 2025: result (evaluated once, 2026-12-26 12:56)

Rules: `real_ball_2025_design.md`. Full output: `logs/real_ball_2025_result.log`. Numbers per hit: `outputs/real_ball_2025/result.npz`. Never evaluate again.
Learning: 3 matches, 40 useful hits + 3 free sliding or faster ones. Test: 20 matches, 281 useful hits (279 with a forecast 0.5 s ahead).

| Test, 0.5 s ahead (mm) | From -> to | Difference [95 % interval] | p (secondary: Holm) | Result |
|---|---|---|---|---|
| **Primary: ours against rolling** | 94.0 -> 65.3 | -28.8 [-34.1, -23.8] | 1.4e-37 | **confirmed**, 20 of 20 matches |
| 1 extended against ours | 65.3 -> 63.0 | -2.3 [-3.7, -0.8] | 0.029 | confirmed, but small |
| 2 extended against rolling + hop | 93.7 -> 63.0 | -30.8 [-36.6, -25.2] | 4.6e-37 | confirmed |
| 3 ours against rolling, numbers of 2026 | 107.6 -> 79.7 | -27.9 [-31.7, -24.2] | 9.8e-44 | confirmed |
| 4 extended against ours, faster than 1.5 m/s | 91.1 -> 85.3 | -5.8 [-9.2, -2.0] | 0.0026 | confirmed |
| 5 sliding balls | - | - | - | **not made**: 11 free sliding balls, 15 were needed |

What must be said with it:
- The extended filter needs numbers of its own floor: with the numbers of 2026 it is not better than ours (82.1 against 79.7 mm, no test), and 1.0 s ahead it is not better with new numbers either (120.0 against 119.7).
- Learning on the new floor matters for ours, too: 79.7 -> 65.3 mm (no test).
- Sliding balls: not proven. Only 10 balls with a forecast at 0.5 s; ours 110.2, extended 108.1, rolling 151.2 mm.
- The balls turn 9.6 mm behind the place that follows from the field size (2026: 12 mm before it). The rule for this was fixed before the test.
- Same league, same kind of ball and wall as in 2026. "Another event and floor", not "any floor".

**Note of 2027-01-01: the fifth test and Holm's correction.** The locked program corrects for the tests that are carried out, here four. In the final test in simulation, the test that was not run stayed in the correction with p = 1. If the missing fifth test is counted in the same way here, test 1 (extended against ours) has p = 0.058 instead of 0.029 and is not confirmed. Tests 2, 3 and 4 stay confirmed (6.1e-37, 1.2e-43 and 0.0039). The paper says this next to the result.

## Afterwards: where does the gain come from? (analysis, no test)

`experiments/real_ball_2025/memory25.py`, `logs/real_ball_2025_memory.log`. A slip filter that forgets the spin at every bounce, learned on the same 40 hits, has 87.5 mm (rolling 94.0, ours 65.3).
- 77 % of the gain (22.2 of 28.8 mm) comes from the memory of the spin (2026: about 70 %). Better in 20 of 20 matches.
- Across the hit the whole gain comes from the memory (-12.6 of -11.8 mm). Before the hit most comes from the sliding phase (-13.0 of -19.2 mm): more balls slide there on this field.
- A filter that may choose learns that 90 % of the spin survives (2026: 71 to 76 %).

## Afterwards, 27 December: networks, second loss, extended filter at the first event (analyses, no tests)

**Networks (corrects an unfair comparison).** `net25.py large` ("372 hits") took its learning steps only on the hits of 2026 and corrected a rolling filter with the constants of 2026. Do not use its result (79.6 mm). Fair runs with rules written before: `net_fair.py`, logs `real_ball_net_fair_*.log`, text and table by `paper/add_net.py`.
Error 0.5 s ahead on 2026 / 2025: network on the rolling filter with few hits 69.9 / 83.8, with many 68.0 / 64.2; ours 74.7 / 65.3; network on ours with few hits 67.6 / 65.8, with many **65.3 / 61.7** mm.
- With several hundred hits a network is better than ours at the first event (+6.7 [+2.7, +10.6]) and not clearly different at the second (+1.1 [-1.0, +3.6]).
- On top of our filter it is best at both events. Without hits of the event itself it is worse than ours (by 9.9 and 11.7 mm).

**Why the gain differs between the events.** `review_2026-12-26/second_loss.py`: the speed lost while sliding after the wall is 19 % in 2026 and 30 % in 2025, and the gain follows it (rank correlation 0.77 over 37 matches).

**Extended filter on the 242 hits of the first event** (`review_2026-12-26/extended_first_event.py`, constants of the old hits, run once): 71.8 mm, ours 74.7 (-2.8 [-5.4, -0.3]). It closes about a third of the gap to the best network.
**What the network corrects there** (`review_2026-12-26/net_corrects.py`): mostly forecasts from the first 0.1 s after the hit (104 -> 70 mm), and the path along the wall of fast balls.
