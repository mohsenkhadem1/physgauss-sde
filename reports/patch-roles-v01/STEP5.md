# Patch roles, step 5: seed-averaged roles, refined stiffness basis, no-split prior, entropy planner, predictive calibration

Step 5 ran in development mode. Tuned items are listed in `runs/patch-roles-v02/step5/TUNING-LOG.md`.

- Code: `scripts/patch_roles_v02/step5_*.py`.
- Outputs: `runs/patch-roles-v02/step5/` (`cases/`, `sens/`, `summary.json`, `logs/`).
- No sealed files were touched. Nothing was committed or installed.
- **S1 was not run.**

## 1. Gate at 30 N (refined stiffness basis)

The new **topfine** basis adds 65 fine basis functions under the top face to the 84 dense ones (149 in total). It did not close the gate: with the commanded loads known on full Bright, adding supports still gains +21.4 / +12.8 nats (0F1S / 0F2S over 0F0S). With the dense basis the gain was +19 / +16.

- **30 N: the gate still fails.** The press-local error at 30 N is not representable as a stiffness field.
- **10 N:** passes, as in step 4 (dense basis, P(0F0S) = 0.66).
- Topfine costs about 2× per evaluation and its sensitivities take 21 min per case, so the reruns used the dense basis.

## 2. Seed-averaged role posteriors

Setup:
- Configurations: 0F0S, 1F0S, 1F1S, 2F0S. Support-only configurations were dropped; they were ≥ 1000 nats behind in every step-4 hidden run.
- Three seeds per case. Seeds 0–1 of 0F0S, 1F0S and 1F1S reuse the identical step-4 runs; everything else is new.
- Evidence is averaged as log mean_s Z_s.
- Force patches may not overlap: |c1 − c2| > h1 + h2 + 5 mm.

**Estimator finding:**
- The SMC evidence for 1F1S is budget-biased. On full Bright and low Bright seed 0, 1024 × 10 gave log Z about 9–10 nats lower than 2048 × 12.
- With the larger budget, the seed spread for 1F1S is still 3–19 nats.
- So role posteriors in the 1–20-nat range are estimator-limited.

| case | P(true 1F0S), seed-averaged | log Z vs 1F0S: 1F1S / 2F0S | seed spread 1F1S (nats) | Fy at 0.5 s (3 seeds; true −10 / −30 N) | D2 step 5 / step 4 / oracle (mm) | hidden D1 step 5 / step 4 / oracle (mm) |
|---|---|---|---|---|---|---|
| low Bright | 0.006 (per seed 0.003 / 0.68 / 0.89) | +5.7 / −6.5 | 8.6 | −9.0, −9.0, −9.0 | 0.062 / 0.061–0.063 / 0.066 | 0.051 / 0.049–0.053 / 0.039 |
| low Bleft | 0.000 | +17.7 / −3.7 | 12.1 | −9.8 (all) | 0.042 / 0.042 / 0.040 | 0.089 / 0.083–0.094 / 0.050 |
| low Bcentre | 0.026 | +4.3 / −4.0 | 15.1 | −9.6, −9.5, −9.8 | 0.052 / 0.051–0.053 / 0.051 | 0.086 / 0.083–0.087 / 0.049 |
| full Bright | 0.003 | +6.7 / −6.3 | 4.6 | −29.0, −28.9, −28.8 | 0.220 / 0.219–0.221 / 0.223 | 0.068 / 0.068–0.069 / 0.049 |
| full Bleft | 0.000; 2F0S wins at +65.7 | +4.5 / **+65.7** | 2.7 | −28.3, −28.6, −28.3 | 0.089 / 0.089 / 0.097 | 0.310 / 0.304–0.310 / 0.211 |
| full Bcentre | 0.000; 2F0S wins at +29.2 | +16.5 / **+29.2** | 18.8 | −22.9, −23.1, −23.0 | 0.188 / 0.188–0.191 / 0.193 | 0.198 / 0.120–0.194 / 0.140 |

**Roles.**
- After seed averaging, the true role set is not the posterior mode in any case.
- A weak spurious support (1F1S) wins by 4–18 nats at 10 N and on full Bright. That is the same size as the estimator noise above.
- At 30 N in Bleft and Bcentre, the no-overlap prior removed the "split press" mode, but a separate second force patch is still preferred (+30 to +66 nats).
- In Bcentre this second patch biases the resultant force to −23 N against a truth of −30 N; step 4 had −24 to −32 N.

**Force and prediction.**
- Elsewhere the final force is within 2–10%. Location error is 0.9–5.5 mm, as in step 4.
- D2 and the hidden-D1 response are unchanged from step 4 within 0.01 mm. The exception is full Bcentre hidden D1: 0.198 mm against 0.120–0.194 mm in step 4.
- D2 stays at oracle level. Hidden D1 stays 1.3–1.8× the oracle.

## 3. Planner with a role-entropy objective (low Bright)

- **Objective:** J = expected D2 risk (0.25 mm) + 1.0 × expected role-set entropy + 0.05 per press. Candidates were all bank presses, including the window press.
- **Expected D2 risk was 0 for every action**, so the choice rests on the entropy term alone.
- **The planner never picked the window press (x = +0.05).** Expected entropy reductions are nearly flat across candidates (within 0.03–0.07 nats), and it picked +0.03, +0.09 or +0.06 depending on the seed, or proceed.

Both the planner's own choice and the window press were executed, with seed-0 particles:

| executed press | P(1F0S) | log Z(1F1S) − log Z(1F0S) | Fy [90%] | D2 | hidden D1 |
|---|---|---|---|---|---|
| none (seed-averaged) | 0.006 | +5.7 | −9.0 [−9.9, −8.1] | 0.062 | 0.051 |
| **planner's choice, x = +0.03** | **0.29** | +1.6 | −9.2 [−10.0, −8.4], truth covered | 0.066 | 0.048 |
| window, x = +0.05 (hand-picked) | **0.97** | −2.8 | −9.3 [−10.1, −8.5], truth covered | 0.066 | 0.046 |

- Without hand-picking, the planner's press does help: the true role set rises to 0.29 and the force interval now covers the truth.
- It is clearly worse than the window press.
- The pre-posterior entropy estimate, from 512 particles × 48 draws, cannot resolve the difference between candidates.

## 4. Predictive calibration and risk

- **Calibration factor κ:** the z-RMS of a D0-only commanded fit predicting the held-out commanded D1. Values were low 0.27 / 0.73 / 0.51 and full 0.58 / 1.01 / 0.93 (Bright / Bleft / Bcentre).
- **κ scales the discrepancy predictive** in every hidden run.

| threshold | mean risk | exceed rate | Brier | Brier of constant climatology |
|---|---|---|---|---|
| 0.10 mm | 0.76 | 0.31 | 0.44 | 0.21 |
| 0.15 mm | 0.62 | 0.29 | 0.44 | 0.21 |
| 0.20 mm | 0.57 | 0.17 | 0.52 | 0.14 |
| 0.25 mm | 0.52 | 0.06 | 0.44 | 0.05 |
| 10% of predicted RMS | 0.67 | 0.12 | 0.51 | 0.10 |
| 20% of predicted RMS | 0.47 | 0.00 | 0.46 | 0.00 |

The table covers 52 targets. **Risk is still worse than climatology at every threshold.**
- κ < 1 sharpens the low-amplitude predictive, but the risk is driven by full-amplitude targets.
- There, κ ≈ 1 and the shared/near-field predictive sd is 0.11–0.20 mm.
- It is also driven by the hidden-D1 variance blow-up from particles with unobservable force patches, which is still not fixed.

## 5. Compute

- About 22.5 GPU-process hours of SMC in step 5. This includes a 1F1S at 2048 × 12 taking 88–97 min per seed (batch 32 for memory).
- Topfine sensitivities took about 2 h CPU (6 cases × 21 min, two chains).
- Probe truth: 10 min CPU.
- GPUs A and B only, at most 3 processes. Twice a `kill` on a `ps | grep` match hit my own shell; no job was affected.

## 6. Next step

1. **Evidence estimator first.** Role decisions now hinge on 2–20 nats, which is the size of the SMC bias and spread. Use thermodynamic integration or bridge sampling on the 1F1S vs 1F0S pair, or a much larger budget for those two configurations only.
2. **Model the 30 N press-local nonlinearity explicitly.** One option is a second-order load-amplitude term in the near-field response. This should both close the gate and remove the second force patch in Bleft and Bcentre.
3. **Planner:** estimate role-entropy gains with per-configuration importance sampling (more draws, configuration-stratified), or use a direct "discriminate 1F0S vs 1F1S" objective such as the expected Bayes factor.
4. **Risk:** robustify the hidden-D1 predictive by dropping or downweighting unobservable-patch particles, and fit κ per target type on several held-out commanded episodes.
5. Then S1.
