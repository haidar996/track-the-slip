# When the rules were locked

The tests of the paper were locked before their data existed or were read. A lock is a commit with the rules, the
programs and the SHA-256 checksums. The locks were made in our private working repository. This repository is a copy of
the files that belong to the paper; its own history starts later and is not evidence for the dates. The table lists the
original commits. The dates are those of our own computer, not of a public registry.

| Commit | Date | Message |
|---|---|---|
| `3c3be2dd00ec3ebbdc259ef5c3bb74ada9aac064` | 2026-12-24 17:25:37 +0300 | FREEZE: protocol of the final test (test v2) accepted and locked |
| `ede19a628883e33acfa4f8bdf15af8da2c87fe3f` | 2026-12-25 12:08:47 +0300 | LOCK: rules and numbers of the test on real balls; final test parts 2 to 5 |
| `42fbdb60c35c0992d07ad0537a8e209eec99adce` | 2026-12-25 12:37:39 +0300 | LOCK 2: the IMM joins the test on real balls |
| `b5671624143a23b5cce623248d62ab0e838e3e7f` | 2026-12-26 04:58:57 +0300 | Catch test with the modern planner: free view for the camera, three rehearsals on development launches, amendment 2 in force, settings locked before the first final launch |
| `a35038ed63dba6ef491ad4786452b0749cd4918d` | 2026-12-26 06:55:02 +0300 | Locked test on another event (RoboCup 2025): final rules, program, rehearsal on old matches; nothing of the test read |
| `3bf6915c9c1dba22b84f96a9e468cc945e1fb44f` | 2026-12-26 13:09:20 +0300 | Rules and program of the test on sliding balls, before the extended filter was run on them; email to the league with RoboCup 2025 |
| `0d1466097f7aa618854cb9919e8ad34e8eafcdc3` | 2026-12-26 14:03:16 +0300 | Larger catch test locked: rules, program and rehearsal; no launch of the test exists yet |

The comparison on sliding balls (`3bf6915`) is not a locked test in the sense of the paper: its rules are older than the run, but
the matches were already known. The paper calls it an analysis.

Checksum lists: `docs/protocol_v2_files.txt` (final test in simulation), `docs/real_ball_test_files.txt` (RoboCup 2026),
`docs/real_ball_2025_files.txt` (RoboCup 2025), `docs/catch_mppi_lock.json` and `docs/catch_test_2_files.json` (catching).
Some files in these lists are not in this repository: see "What is not here" in `README.md`.

## A test whose rules were public before its data could exist

For the locked test of the spin memory against a learned constant slip (`docs/constant_slip_test_design.md`) nobody has to
trust our dates. Its rules, its program and its checksums were uploaded to this repository before 2026-12-28 21:35:00 UTC.
All its launches follow from one public random number, round 6768756 of drand (League of Entropy), which was published at
that time: <https://api.drand.sh/public/6768756>. So nobody could know the launches when the rules were fixed. The time of the
upload, 2026-12-28 21:19:00 UTC, is in GitHub's activity record of this repository:
<https://api.github.com/repos/haidar996/track-the-slip/activity>. The test was evaluated once, on 2026-12-29
(`docs/constant_slip_test_results.md`).

| Commit of our working repository | Date | Message |
|---|---|---|
| `de2db4b932b5e0fa3bb70b594bfc61683e9b17b0` | 2026-12-29 00:18:46 +0300 | LOCK: test of the spin memory against a learned constant slip in simulation; rules, program and checksums; the launches follow from a public random number that is published after the upload of the rules |

## Analyses after the tests

These analyses are not tests. Their data were known, because the tests had been evaluated before. Their rules or programs
were committed before the first run whose result we report. The paper calls them analyses.

| Commit | Date | Message |
|---|---|---|
| `b0c6620fae7cf2fad765d5f2b77e861e2d3ebfe0` | 2026-12-25 17:18:25 +0300 | Rules and programs of two extra checks, before their first run: spin memory off/on/learned for all 5 cameras, honest uncertainty |
| `5e132ce8fdbd5d07c1e04058b79e7f1a9b5cd8d4` | 2026-12-27 13:05:31 +0300 | Rules and program: fair network with much data on real balls (corrects net25 large) |
| `fc78b59cd4e9332a4d9b95b0778a27ec82ed621e` | 2026-12-27 13:20:18 +0300 | Rules and program: the same network on the slip filter, real balls (before the first run) |
| `24ccfd7d949913d789f0c4d89263500e26ae3c48` | 2026-12-27 13:31:52 +0300 | Rules and program: extended filter on the 242 hits of the first event, an analysis after the test (before the first run); what the network corrects |
| `7b8ac9a0930f8292bd57e5971380a68ad4b07bb5` | 2026-12-27 13:51:36 +0300 | Rules and program: is the spin needed as a state, or would a learned constant slip after a bounce do the same? (before the first run) |
| `476f9a746eca270b773f9b345a8cb8bebe3d4089` | 2026-12-27 13:53:50 +0300 | Rules and program: the hop after the wall as independent evidence for the spin of the real balls (before the first run in this form) |
| `394fcbf1fc01e1bc5486e77c9d443c2815dfdb69` | 2026-12-27 13:57:27 +0300 | Rules and program: real balls seen by a robot-like camera (before the first run); restitution variant on the learning hits |
| `368a463ed123df240caad31946742fad153d5a43` | 2026-12-27 14:03:08 +0300 | Rules and program: does the memory of the spin help on real balls that still slide before the wall? (before the first run) |
| `c63a2cd2ba4f7286ca2a62b9893883ae8e05bc03` | 2026-12-27 14:05:58 +0300 | Rules and program: particle filter with the same physics against our Kalman filter (before the run on all launches) |
| `15320c8436fb96c1c5247402355e9a70d00d1fd6` | 2026-12-27 14:08:19 +0300 | Constant-slip filter for all five cameras and simulators B, C, D (program, before the runs) |
| `66211b6bfd6df290e555e77912748288a036a8e2` | 2026-12-27 14:11:34 +0300 | Programs: learned constant slip with 10 real hits, transfer between events, and where the memory helps in simulator C (before the runs) |
| `6a02b1fd9f93817200f8ee103e8075c9b6035671` | 2026-12-27 14:14:46 +0300 | Rules and program: sigma-point filter with the same law against our extended Kalman filter (before the first run) |
| `8fbe7fb4c27ce0e295eec4d54627784a6a1b9f6c` | 2026-12-27 22:10:30 +0300 | Corner balls: rules and program for reading more public matches in batches of 3 GB (nothing downloaded yet); matches that are on the server twice counted once |
| `e58869382fa88fad3fdeea8c6decf01c45932d32` | 2026-12-27 22:23:23 +0300 | Rules and programs before the first run: wall hits that the selection leaves out, learned inertia on real balls; reproduction of both filters from the paper alone |
| `c3a587ebdf5a1d085f6db6e9593c5c9f0aa9c824` | 2026-12-27 22:39:07 +0300 | Rules and program before the first run: is the GRU behind only because it is one network for five cameras? (development launches) |
| `332c0b6c5c2481b96b73e8f7679ea94af56fbd8e` | 2026-12-27 22:43:05 +0300 | GRU for one camera: same camera noise calculated in one step (checked number by number), launches of similar length in a batch; before the first finished epoch |
| `80912bf65b1c9fc86603191b7a070048432e58e1` | 2026-12-27 22:45:01 +0300 | GRU for one camera: very short launches keep at least 60 pictures (the run stopped in the first epoch); number of the equation in the rules corrected |
| `bb53440538b8c459d9b915aef71af5d7b367395f` | 2026-12-29 12:59:03 +0300 | Rules, programs and frozen constants of the comparison with the closest idea (path fit) and with an uncertain place of the wall; the test hits were not used yet |

**Two analyses of 29 and 30 December 2026 have no such commit:** the slip fixed at 12 values (`docs/slip_sweep_design.md`) and
the tests repeated with corrected programs (`docs/corrected_programs_design.md`). Their rules were written before the first run,
but they were committed only together with the results. So the commits do not prove this order. The logs of the second analysis
name the checksum of its rules (`8196bebde95b21dc`, the first 16 digits of the SHA-256 of that file).

**The repetition of the catching tests and of the networks on top of a filter** (`docs/corrected_catching_design.md`, 31 December
2026 and 1 January 2027): its rules were written before the first run at 19:08, but they were committed while the runs went on
(`69952bba6701ea74c3593c510ea3a41f467b80c7`, 2026-12-31 20:04:33 +0300). At that time no share of the catching runs had been
looked at. Of the networks one single result had been seen (`docs/corrected_catching_results.md`, "Seen too early"). The logs name
the checksum of the rules (`eee5a47e3e14ea38`).
