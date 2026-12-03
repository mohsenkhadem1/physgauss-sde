# Patch roles, step 6: reliable evidence, 30 N nonlinear near-field term, Bayes-factor planner, risk

Development mode; everything tuned is listed in `runs/patch-roles-v02/step6/TUNING-LOG.md`.

- Code: `scripts/patch_roles_v02/step6_*.py`.
- Outputs: `runs/patch-roles-v02/step6/` (`bridge/`, `planner/`, `calib/`, `cases/`, `calibration.json`, `logs/`).
- No sealed files were touched. Nothing was committed or installed. **S1 was not run.**
- No new hidden-run SMC was done in step 6. All role and prediction numbers use the step-5 particle sets: 3 seeds per case.

## 1. Bridge-sampling evidence (`step6_bridge.py`)

Method:
- Meng–Wong iterative bridge sampling.
- The step-5 SMC particles serve as posterior draws.
- The proposal is a Gaussian mixture in logit-unit coordinates, fitted on the *other* seeds' particles, plus a 10% broad component, with 16,384 proposal draws.
- Each seed gives an independent estimate.
- Cost is 30–100 s per configuration-seed, against 15–95 min for an SMC run.

Results: Δlog Z is relative to 1F0S (the true set). "Spread" is the max − min over the 3 seeds. P is the posterior under the step-5 role prior over {1F0S, 1F1S, 2F0S}.

| case | 1F1S Δlog Z (bridge spread / SMC spread) | 2F0S Δlog Z (bridge spread) | 1F0S bridge spread | P(1F0S) | P(1F1S) | P(2F0S) |
|---|---|---|---|---|---|---|
| low Bright | **+1.8** (3.2 / 8.6) | −7.2 (0.1) | 0.1 | **0.26** | 0.74 | 0.00 |
| low Bleft | +13.0 (0.6 / 12.1) | −5.0 (0.2) | 0.1 | 0.00 | 1.00 | 0.00 |
| low Bcentre | +7.9 (1.1 / 15.1) | −1.5 (0.7, 1 seed rejected) | 0.2 | 0.00 | 1.00 | 0.00 |
| full Bright | +9.4 (2.0 / 4.6) | −7.4 (1.2) | 0.5 | 0.00 | 1.00 | 0.00 |
| full Bleft | +4.6 (1.5 / 2.7) | **+63.9** (0.1) | 0.3 | 0.00 | 0.00 | 1.00 |
| full Bcentre | +13.0 (2.4 / 18.8) | **+28.6** (0.7) | 0.3 | 0.00 | 0.00 | 1.00 |

- **Spreads are much smaller than SMC's.** Bridge spreads are 0.1–0.5 nats for 1F0S, 0.1–1.2 for 2F0S and 0.6–3.2 for 1F1S. SMC spreads were 0.7–19 nats.
- **The decisions are now resolved, except at low Bright.** The spread is well below the decision margin in 5 of 6 cases (margins of 4.6–64 nats against spreads ≤ 2.4). Low Bright remains a genuine near-tie: margin 1.8, spread 3.2.
- **The resolved answer is still the wrong role set.** A spurious support (1F1S) wins at 10 N and on full Bright, and a second force patch wins in full Bleft and Bcentre.
- **The SMC bias is confirmed.** Bridge log Z for 1F0S is 1–2 nats higher than SMC's.
- **Caveats on the estimator:**
  - For 1F1S the proposal ESS is only 1–8 of 16,384. That configuration's posterior is multimodal in the support location, so its bridge estimate may still be biased.
  - One 2F0S estimate failed numerically (40,691) and was rejected by the |bridge − SMC| > 30 rule.

## 2. Explicit press-local nonlinearity at 30 N (`step6_model.py`)

The term added for each commanded episode is (F(t)/30 N)² × Σ_j β_j φ_j(x − p_e). The φ_j are 9 bumps around the press × 3 directions, with β ~ N(0, s²) and s inferred; it is integrated out exactly.

Gate result (full Bright, commanded loads, supports allowed):
- log Z(0F0S) = 23676.05, **+22 nats over step 4**. The term explains a large part of the D0/D1 data.
- **0F1S is still +18.7 nats** (step 4: +18.8). **The 30 N gate still fails.** I stopped the run before 0F2S, since the outcome was already decided.
- Spurious supports exploit something the quadratic near-field term does not capture.
- The second-force mode in Bleft and Bcentre was not rechecked with this term. In the hidden episode the term would need the unknown press location and timing; it is not implemented there.

## 3. Expected-Bayes-factor planner (`step6_planner.py`)

The objective is D(x) = E[log BF01 | 1F0S] − E[log BF01 | 1F1S]. Each configuration uses its own (pooled) particles, with 256 draws per configuration.

| case | choice | D at choice | D and rank of the window press x = +0.05 |
|---|---|---|---|
| low Bright | x = 0.00 | 36.6 | 28.0, rank 7 of 8 |
| full Bright | x = +0.09 | 81.6 | 77.6, rank 3 |
| low Bcentre | x = −0.09 | 3337 | 3255, rank 6 |

- **It does not find the window press.** Every candidate is predicted to be decisive (P(correct) > 0.9, D ≥ 27 nats), and the differences between candidates are small relative to D.
- That contradicts the executed outcomes from step 5. In low Bright, x = +0.03 moved P(1F0S) only to 0.29, while x = +0.05 moved it to 0.97.
- **The particle predictive is far too confident.** Likely causes:
  - the discrepancy shared with the observed episodes is ignored for a new press;
  - the stiffness-field shift is ignored;
  - the particle sets of the two configurations sit in disjoint regions, so log BF saturates.
- The low-Bright choice, x = 0.00, is a replicate of the D0 site. It only looks informative because the shared discrepancy is ignored.

## 4. Risk (`step6_calib.py`, `step6_rean.py`)

**Scale factor κ.** It is the rms z of 6 held-out commanded predictions (D0→D1 and D1→D0 for each world): **low 0.54, full 0.99**. Per-prediction z values are 0.27–0.73 at 10 N and 0.58–1.42 at 30 N.

The re-analysis of all 18 step-5 hidden runs applies κ_amp and down-weights unobservable-patch particles for the hidden target. It covers 36 targets.

| threshold | mean risk | exceed rate | Brier | Brier of the base rate |
|---|---|---|---|---|
| 0.10 mm | 0.75 | 0.33 | 0.42 | 0.22 |
| 0.15 mm | 0.75 | 0.33 | 0.42 | 0.22 |
| 0.20 mm | 0.67 | 0.19 | 0.58 | 0.16 |
| 0.25 mm | 0.62 | 0.08 | 0.52 | 0.08 |
| 10% of predicted RMS | 0.63 | 0.17 | 0.44 | 0.14 |
| 20% of predicted RMS | 0.58 | 0.00 | 0.58 | 0.00 |

- **Risk is still worse than the base rate at every threshold.**
- **D2:** with κ the predictive sd falls to 0.035–0.046 mm at 10 N. Coverage is 0.83–0.95; it was ≥ 0.95 in step 5.
- **Hidden D1:** the down-weighting rule is not enough. The predictive sd is still 30–500 mm, because more than 10% of the particles carry unobservable-patch variance. Its risk is therefore ≈ 1 everywhere, while realised errors are 0.05–0.32 mm. This dominates the poor Brier scores.
- **Errors are unchanged from step 5.** D2 is 0.042–0.221 mm, at oracle level. Hidden D1 is 0.049–0.321 mm.

## 5. Compute

- **GPU, about 3.5 h:** bridge sampling for all configurations and seeds of the 6 cases, about 1.2 h; the 30 N gate (stopped after 0F1S), about 1.1 h; the planner, about 0.5 h; held-out commanded fits, about 0.5 h; re-analysis of the 18 runs, about 0.3 h.
- GPUs A and B only, at most 3 processes. Waiter processes were stopped by their own saved PIDs.

## 6. Next step

1. **The answers are stable but wrong.** With reliable evidence, 5 of 6 cases resolve to a wrong role set by margins well above the estimator noise. The model, not the sampler, prefers the spurious patches.
2. The remaining lever is the model class for the press region and the support term. Two options:
   - restrict the support role to physically plausible places, such as the glued base or faces with contact;
   - add a hidden-press nonlinear near-field term, conditioned on the force patch location, with a two-pass amplitude profile.
3. **Planner:** include the shared discrepancy and the z-field posterior in the pre-posterior, or validate D(x) against executed probes before use.
4. **Risk:** truncate or drop particles whose force patch is unobservable before predicting the hidden response. Calibrate κ per target type.
5. Then S1.
