# Frozen Protocol — B6

**Written:** 2026-11-24  
**Rule:** this file is committed BEFORE the final test renders run. Nothing below may change after the first render completes.

---

## 1. Final test data

- **Seed:** 20261101 (written to `final_test_plan.json` on 2026-11-01, before any method existed)
- **Launches:** `sample_launches(np.random.default_rng(20261101), arena, k=10)` → 50 speeds × 10 = 500 launches
- **Camera:** `camera_settings_locked.yaml` (3 m, 49°, 480×480, 60 Hz, same scene XML)
- **Physics variants:** matched (standard friction), mismatch (A1 design, `--physics mismatch`)
- **Noise seeds:** `apply_condition` seed = 1000 + launch index (same rule as development data)
- **Why new data:** `split_500.json` test set was inspected during Phase 0 and used in the μ-vs-E decision — it is development test only

---

## 2. Frozen estimators

All hyperparameters are locked at the values in the JSON files below. No further tuning is permitted.

| estimator | parameter file | trained on |
|-----------|---------------|------------|
| ekf19b_fit | `outputs/fit_constants_train.json` | matched train |
| ekfmu_grid | `outputs/ekf_mu_grid_val.json` | matched val |
| ekfmu_h05 | `outputs/ekf_mu_learned_h05.json` | matched val |
| knet | `outputs/knet_train.json` (matched weights) | matched train |
| ekfimm | `outputs/ekf_imm_<cond>.json` per condition | matched val |
| ekfmu_h05 (mismatch-retrain) | `outputs/ekf_mu_learned_h05_mismatch.json` | mismatch val |
| knet (mismatch-retrain) | `outputs/knet_train_mismatch.json` | mismatch train |
| ekfimm (mismatch-retrain) | `outputs/ekf_imm_<cond>_mismatch.json` per condition | mismatch val |

---

## 3. Evaluation protocol

- **Conditions:** all 11 (ideal, noise, dropout_flagged, dropout_silent, delay, all, noise_real, all_real, plane, all_plane, dropout_silent_noisy)
- **Core 5:** ideal, noise, all_real, all_plane, dropout_silent_noisy
- **Primary metric:** h0.5 (RMS position error at 0.5 s prediction horizon, metres)
- **Secondary metrics:** now_pos, now_vel, h0.2, h1.0, NIS, NEES, conformal coverage at 90%/95%
- **Statistical test:** Wilcoxon signed-rank (per-launch RMS), Holm correction over the primary family
- **Bootstrap CI:** 1000 resamples, BCa, on per-launch RMS launch-mean

---

## 4. Primary endpoint (pre-registered)

> **ekfmu_h05 h0.5 mean RMS on matched physics, Wilcoxon signed-rank vs ekf19b_fit, Holm-corrected over all 5 core conditions × 2 estimators (ekfmu_h05 + ekfimm) = 10 tests, one-tailed p < 0.05.**

This corresponds to plan §8 item 4: "h0.5 test, per condition, ekf-μ-h05 and ekf-imm vs ekf19b_fit, both physics, Holm over the family."

**Expected direction:** ekfmu_h05 < ekf19b_fit (learned filter better than hand-tuned). We commit to this direction now. Any result in the opposite direction is reported as-is; we do not retest or select.

---

## 5. Render commands

```bash
# matched physics (run first, seed 20261101 baked into sample_launches call)
nohup python3 -u experiments/step_0c_generate_500_with_arm.py \
    --seed 20261101 --out final_test \
    >> outputs/final_test_matched.log 2>&1 &

# mismatch physics (run in parallel)
nohup python3 -u experiments/step_0c_generate_500_with_arm.py \
    --seed 20261101 --out final_test_mismatch --physics mismatch \
    >> outputs/final_test_mismatch.log 2>&1 &
```

Expected duration: ~90 min each (confirmed from development render: 90.5 min for 500 launches, 3 workers).

---

## 6. B7 rule

Run the final evaluation script **once**. Report every number it produces. Never re-run to pick a better result.

---

## 7. Amendments (recorded before the run they affect)

**Amendment 1 (2026-12-10, user-approved): hindsight row and transfer arm on final test 1.**
- *What:* (a) compute the hindsight bound for the final-test mismatch launches (`experiments/step_3d_hindsight_any.py`,
  the same code and grid as dev Step A; verified to reproduce dev launches 2 and 4 exactly);
  (b) re-run `PHYSICS=mismatch ARM=retrain step_5b_eval_final_test.py` **only to add the hindsight reference row**;
  (c) run `ARM=transfer` (matched-tuned parameters on mismatch physics) as a new **secondary** arm, with no Holm family.
- *Why it is not selection:* the evaluation is deterministic and every estimator keeps its frozen parameters, so all
  existing retrain numbers must come out identical. Before overwriting, the old `final_test_eval_mismatch_retrain.json`
  and `_errors.pkl.gz` are copied to `*_v1.*`, and the rerun is checked against them (every existing cell equal).
  Any difference is reported, not hidden.
- *Primary endpoint:* unchanged (same estimators, same family of 10 tests, Holm).

---

**Amendment 2 (2026-12-23, user-approved): section 8 withdrawn, test 1 relabelled, rules for test v2.**
- *Section 8 is withdrawn* before any run was made under it. H2a and H2b were already decided by existing nll/h05 results on the
  validation and test-1 launches, so they were not hypotheses (numbers: `docs/committee_review_2026-12-23.md`, B2). H2c is dropped with
  the study. The training-criterion comparison is now exploratory. The text of section 8 stays below as a record.
- *Test 1 (seed 20261101) is exploratory from now on.* Its camera noise uses the same seeds as the development data (1000 + launch
  index), so it is not independent of them. All test-1 results keep their numbers and are labelled "exploratory".
- *Confirmatory claims come only from test v2.* The plan is `docs/plan_2026-12-23_final.md`, section 5. Its full protocol
  (estimators, parameters, primary test) is written and committed before any test-v2 launch is rendered.
- *Seed rule for test v2.* Sets: A = 1, B = 2, C = 3, D = 4. For set s, everything comes from
  `np.random.SeedSequence([20270110, s, stream])` with stream 0 = launches, 1 = physics parameters, 2 = shuffle of the launch order.
  Camera-noise seed of launch i = 3 000 000 000 + 1 000 000 · s + i. None of these values was used before. Used so far: launches and
  physics 42, 43, 20261101, 20261102, 20261201, 20261202; noise 1000 + i, 7000 + j, and random draws below 2^31 during GRU training
  (the new noise seeds are above 2^31, so those draws cannot reach them).
- *Names used in the paper* (the code keeps its old names): `ekfimm` = "two-level-friction IMM", not a sliding/rolling IMM;
  `mu` = deceleration α in m/s², not a friction coefficient; "hindsight bound" = "best constant pair in hindsight (not reachable)".

---

## 8. WITHDRAWN by Amendment 2 — Phase 2 hypotheses (frozen 2026-12-23, user-approved, BEFORE any Phase 2.1 run)

**Design (2.1/2.3).** The EKF-mu learner (`experiments/step_1c_learn_ekf_mu.py`) is run with four criteria on the
same 350 train launches per condition: `nll` (innovation NLL, existing), `h05` (launch-mean 0.5 s forecast RMS,
existing), and two new ones from Greenberg et al. (NeurIPS 2023, arXiv 2310.00675), reimplemented in
`experiments/okf_state_mse.py`: `okf_f` = state MSE of the filtered state, `okf_1` = state MSE of the one-step
prediction. State = (x, y, vx, vy) against simulator truth, unweighted SI units (Greenberg's plain MSE); log mu is
excluded (no truth under mismatch physics). The two OKF criteria use the same optimiser, bounds, starts, restart rule
and gradient cap as `nll`. The filter code is the frozen `ekf_mu_batch` path (checked: NLL bit-identical).
Runs: 5 core conditions x {matched, mismatch (retrain arm)} x {okf_f, okf_1}. Evaluation: dev split, launch-mean h0.5
(and h0.2, h1.0), plus NIS/NEES. Comparison = paired Wilcoxon over launches + mean-difference CI, as in Phase 1.

**Hypotheses** (dev split; "agree" = |difference of launch-mean h0.5| between any two criteria):
- **H2a:** under matched physics, all criteria agree within 2 mm in every core condition.
- **H2b:** under mismatch physics, at least two criteria differ by more than 5 mm in at least 3 of 5 conditions.
- **H2c:** OKF (best of okf_f/okf_1 on train) is within 2 mm of h05 at h = 0.2 s but more than 2 mm worse at h = 1.0 s.
Each hypothesis is reported as supported or not supported, with the numbers, whatever the outcome.
The one-step vs filtered choice is not a hypothesis: both are reported.
