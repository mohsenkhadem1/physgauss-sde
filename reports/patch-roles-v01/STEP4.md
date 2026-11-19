# Patch roles, step 4: forward-model error, near-field and stiffness-field discrepancy, reruns

Step 4 ran in development mode, so the truths were used freely for diagnostics and choices. Every tuned item is listed in `runs/patch-roles-v02/step4/TUNING-LOG.md`.

- Code: `scripts/patch_roles_v02/step4_*.py`.
- Outputs: `runs/patch-roles-v02/step4/` (cases, disc, sens, meshdiag, summary.json, calibration.json, tests*.json, logs).
- Nothing under fig1, joint_field_identification, stem_trial or the sealed runs was modified. Nothing was committed or installed.
- **S1 was not run.**

## 1. Forward-model error at the true parameters (`step4_meshdiag.py`, CPU)

Errors are noise-free marker RMS in mm against the nonlinear (18,8,9) truth, Bright world.

| model | dofs | linear gravity run | nonlinear gravity run | full 30 N: D0 / D1 / D2 | low 10 N: D0 / D1 / D2 |
|---|---|---|---|---|---|
| (12,5,6) linear, as used so far | 9 750 | 4 s | – | 0.105 / 0.062 / 0.164 | 0.058 / 0.053 / 0.067 |
| (12,5,6) fully nonlinear | 9 750 | – | 140 s per episode | 0.094 / 0.071 / 0.098 | 0.064 / 0.061 / 0.064 |
| (12,8,6) linear | 15 600 | 7 s | 247 s | 0.088 / 0.065 / 0.143 | |
| (12,8,9) linear, with nonlinear gravity + tangent | 22 800 | 11 s | 368 s | 0.087 / 0.067 / 0.140; with correction 0.086 / 0.066 / 0.140 | |
| (24,8,12) linear, with nonlinear gravity + tangent | 58 800 | 36 s | 1015 s | 0.090 / 0.063 / 0.132; with correction 0.086 / 0.058 / 0.132 | |
| truth mesh (18,8,9) linear, with nonlinear gravity + tangent (inverse-crime reference) | 33 744 | 15 s | 537 s | 0.064 / 0.024 / 0.124; with correction 0.066 / 0.012 / 0.123 | 0.021 / 0.022 / 0.035; with correction 0.011 / 0.004 / 0.026 |

How to read this:
- **Refining the mesh removes only 10–20% of the error.** Even 6× the dofs leaves 0.06–0.13 mm at 30 N.
- **Linearising about the gravity-loaded state helps only on the truth's own mesh.** The nonlinear-gravity offset plus tangent cuts error there to 0.004–0.026 mm at 10 N. On every other mesh it changes almost nothing, so most of the "model error" is the difference between two discretisations, including the truth's own discretisation error. That is consistent with the COMSOL check, which found 0.09–0.16 mm.
- **At 30 N there is an additional nonlinear near-field error of 0.06–0.12 mm** at markers under soft-region presses (D0 and D2 in Bright). It remains even on the truth mesh.
- **Cost:** per-evaluation cost of the bank-based SMC scales with mesh size (bank memory about 3–8× for (12,8,9)), and the support compliance would no longer fit on the GPU.
- **No forward-model change was adopted.** The best accuracy-for-cost option is to keep (12,5,6) and model the error (Sections 2–3).
- The residual is concentrated at the markers next to each press, plus a component shared across episodes.

## 2. Gate: commanded loads, supports allowed (oracleK, Bright)

Entries are log Z relative to 0F0S, with the posterior of 0F0S under the role prior in brackets.

| discrepancy model | 10 N: 0F1S / 0F2S [P(0F0S)] | 30 N: 0F1S / 0F2S [P(0F0S)] |
|---|---|---|
| step 3 (shared, v4) | +44 / +71 [0.00] | +186 / +224 [0.00] |
| **near-field** (variance s² exp(−d²/l²) around each press, plus shared smooth, plus episode iid; fit on commanded D0+D1) | +49 / +60 [0.00] | +188 / +229 [0.00] |
| near-field + **stiffness field**, 30 RBFs (log-E perturbation, linearised at the reference material, integrated out exactly) | +0.6 / +2.1 [0.21] | +25 / +24 [0.00] |
| near-field + stiffness field, **84 RBFs (dense)** | **−0.7 / −2.3 [0.66]: passes** | +19 / +16 [0.00]: fails |

- The stiffness field raises log Z(0F0S) by +234 nats at 10 N and by +704 at 30 N. The spurious-support margin at 30 N falls from about 200 to about 19 nats.
- Identity tests pass against dense Gaussians: near-field marginal 4e-10, stiffness-field marginal 3e-10.

## 3. Hidden reruns (near-field + dense stiffness field, K = 2, two seeds)

Budget: support configurations 2048 × 12, others 1024 × 10. Truth: one force at the window, no extra patch.

| case | seed | posterior | P(1F0S) | loc err (mm) | Fy [90%] | force cov | D2 step 4 / step 3 / oracle (step 4) | hidden D1 step 4 / step 3 / oracle (step 4) |
|---|---|---|---|---|---|---|---|---|
| low Bright | 0 | 1F1S 0.996 | 0.004 | 5.5 | −9.0 [−9.9, −8.1] | 0.64 | 0.063 / 0.112 / 0.066 | 0.053 / 0.093 / 0.039 |
| low Bright | 1 | **1F0S 0.68**, 1F1S 0.32 | **0.679** | 4.9 | −9.0 [−9.9, −8.1] | 0.67 | 0.061 / 0.112 | 0.049 / 0.093 |
| low Bleft | 0 / 1 | 1F1S 1.00 / 1.00 | 0.000 | 0.9 / 0.9 | −9.8 [−10.3, −9.2] / −9.8 [−10.3, −9.3] | 1.00 / 1.00 | 0.042 / 0.043–0.045 / 0.040 | 0.094 / 0.083 vs 0.115–0.122 / 0.050 |
| low Bcentre | 0 / 1 | 1F1S 0.98 / (1F1S 0.69, 2F0S 0.30) | 0.024 / 0.016 | 2.1 / 2.8 | −9.6 [−10.3, −9.0] / −8.9 [−10.4, −5.6] | 0.90 / 0.97 | 0.053, 0.051 / 0.062 / 0.051 | 0.083, 0.087 / 0.162–0.168 / 0.049 |
| full Bright | 0 / 1 | 1F1S 0.999 / (**1F0S 0.21**, 1F1S 0.79) | 0.001 / 0.207 | 1.6 / 1.6 | −29.0 [−30.3, −27.6] / −28.9 [−30.3, −27.5] | 0.92 / 0.94 | 0.219, 0.221 / 0.260 / 0.223 | 0.069, 0.068 / 0.093 / 0.049 |
| full Bleft | 0 / 1 | 2F0S 1.00 / 1.00 | 0.000 | 2.3 / 2.2 | −28.1 [−30.1, −26.0] / −28.0 [−30.1, −25.9] | 0.92 / 0.89 | 0.089 / 0.087 / 0.097 | 0.304, 0.310 / 0.351–0.359 / 0.211 |
| full Bcentre | 0 / 1 | 2F0S 1.00 / 1F1S 1.00 | 0.000 | 2.3 / 0.5 | −24.1 [−26.7, −21.2] / −31.8 [−33.3, −30.4] | 0.57 / 0.56 | 0.188, 0.191 / 0.190 / 0.193 | 0.194, 0.120 / 0.397–0.433 / 0.140 |

**Roles.**
- The true role set reaches 0.68 (low Bright s1) and 0.21 (full Bright s1). These are the first non-zero masses in any step.
- The spurious-patch margins over 1F0S are now −0.1 to +18 nats; in step 3 they were +35 to +209.
- The 2F0S split persists at 30 N in Bleft and Bcentre (+64–70 nats in Bleft).
- Seeds still disagree by up to about 6 nats, which is enough to flip Bright and Bcentre.
- A run with the 30-RBF field (low Bright s0) gave P(1F0S) = 0.87.

**Force.**
- Location error is 0.5–5.5 mm.
- The final force is within 7% of the truth in 8 of 12 runs; the 90% interval covers it in 8 of 12. The exceptions are low Bright at −10% (both seeds), low Bcentre seed 1 at −11%, and full Bcentre seed 0 at −20%.
- Whole-history coverage is 0.56–1.00, median 0.91 (step 3: 0.54–0.83).

**Prediction.**
- D2 now equals the step-4 oracle within 0.01 mm. The stiffness field improves D2 over step 3 at 10 N Bright (0.112 → 0.062 mm), at Bcentre (0.062 → 0.052 mm) and at 30 N Bright (0.26 → 0.22 mm).
- The hidden-D1 error drops by 30–70% against step 3 in every world, but is still 1.2–1.9× the oracle.
- Shared-discrepancy kriging was switched off when the stiffness field is used: it raised the D2 error in the gate runs, and in the reruns it changes D2 by ≤ 0.016 mm (worse at low Bright).

**Uncertainty.**
- D2 coverage is 0.78–1.00.
- log E error is 0.1–1.8%, still mostly not covered.
- The hidden-D1 predictive sd is dominated by a few particles whose force patch is unobservable (huge amplitude variance). Its coverage of 0.99–1.00 is therefore not meaningful; a robust summary is needed.

## 4. Probe test (low Bright) and risk

The candidate presses were the 7 grid sites plus the bank site nearest the MAP force window (x = +0.05).

- **The planner chose "proceed".** All candidates had expected D2 risk 0.000 at 0.25 mm, because the predicted D2 error is about 0.06 mm.
- Both presses were nevertheless executed, with tracked observations, seed 0:

| low Bright, seed 0 | log Z(1F1S) − log Z(1F0S) | posterior | loc err | Fy [90%] | D2 | hidden D1 |
|---|---|---|---|---|---|---|
| no probe | +6.2 | 1F1S 0.996 | 5.5 mm | −9.0 [−9.9, −8.1] | 0.063 | 0.053 |
| **+ press at x = +0.05, at the MAP force window** | **−2.8** | **1F0S 0.971** | 3.2 mm | **−9.3 [−10.1, −8.5]**, truth covered | 0.066 | **0.046** |
| + press at x = −0.03, near the MAP support | +5.9 (2F0S +14.3) | 2F0S 1.00 | 5.4 mm | −11.9 [−13.9, −10.1] | 0.089 | 0.072 |

- **The press at the most probable force window breaks the role confound.** The true role set goes from 0.4% to 97%, the force interval now covers the truth, and the hidden-response error falls 13%.
- **The press near the spurious support makes things worse.** The posterior moves to a two-force split.
- The planner cannot find the useful press, because its objective (D2 threshold risk) is already zero. A role-entropy or force-target objective would be needed.

**Risk.** There is one definition throughout: P(3-D RMS error > δ), from 512 resampled particles and 32 common discrepancy draws. The calibration sweep covers 42 targets (21 runs, D2 and hidden D1):

| threshold | mean risk | exceed rate | Brier | Brier of constant climatology |
|---|---|---|---|---|
| 0.10 mm | 0.93 | 0.29 | 0.61 | 0.20 |
| 0.15 mm | 0.66 | 0.24 | 0.41 | 0.18 |
| 0.20 mm | 0.56 | 0.14 | 0.49 | 0.12 |
| 0.25 mm | 0.50 | 0.05 | 0.43 | 0.05 |
| 10% of predicted RMS | 0.84 | 0.05 | 0.74 | 0.05 |
| 20% of predicted RMS | 0.44 | 0.00 | 0.43 | 0.00 |

- The risk is still not informative: at every threshold it is worse than a constant forecast. It is systematically pessimistic.
- The cause is the wide discrepancy predictive (sd 0.06–0.20 mm) against realised errors of 0.04–0.22 mm on D2. The hidden-D1 sd blow-up adds to it.
- Kriging the shared discrepancy did not help: it was off for the stiffness-field runs and made D2 worse.

## 5. Compute

- About 28.3 GPU-process hours of SMC in step 4, plus about 3 h for the probe stages (two out-of-memory restarts; final batch 32) and about 2 h CPU for the stiffness-field sensitivities (84 RBFs: 12 min per case).
- Mesh diagnostics took about 1.5 h CPU.
- A hidden case takes 2.2–2.5 h, of which the 1F1S configuration takes about 50 min at batch 64. The dense-field configurations with supports first ran out of GPU memory and were rerun at batch 64, and 32 for the three-episode probe runs.
- GPUs A and B only, at most 3 processes.

## 6. Next step

1. **Treat the role problem as a near-tie** caused by evidence noise of about 5 nats. Report role posteriors only with seed-averaged evidences. Raise the 1F1S budget, or use bridge or thermodynamic estimates for the support configurations.
2. **Close the 30 N gap (+19 nats)** with a stiffness field that is finer near the presses, or a press-local nonlinear correction such as a second-order near-field term.
3. **Represent the press class with a two-patch-proof footprint family** (for example an inferred rectangle) to remove the 2F0S splits.
4. **Make risk usable:** replace the discrepancy-dominated predictive with a calibrated one, tuned on held-out commanded episodes, and fix the hidden-D1 sd by excluding unobservable-patch particles.
5. Then S1.
