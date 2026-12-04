# Patch roles, step 7: support prior, hidden-press nonlinearity, inflated planner, particle dropping

Development mode; tuned items are in `runs/patch-roles-v02/step7/TUNING-LOG.md`.

- Code: `scripts/patch_roles_v02/step7_*.py`.
- Outputs: `runs/patch-roles-v02/step7/` (`cases/`, `bridge/`, `roles.json`, `planner/`, `calibration.json`, `logs/`).
- Nothing was committed, installed or sealed. **S1 was not run.**

## 1. Support-role prior: stiff fixtures that are not on the top face

The prior was chosen after seeing step 5: the spurious supports were weak springs, with median k of 150–1000 N/m. The new prior is:
- k between 1e4 and 1e6 N/m;
- no support centre on the top face;
- the evidence normalised by +0.336 nats per support.

Method:
- 1F1S was re-sampled under this prior at 2048 × 12 for seeds 0 and 1.
- The other configurations are unchanged from step 5.
- Evidence is from bridge sampling (step-6 method).

Results: Δlog Z is relative to the true set (1F0S); spread is the seed spread of the bridge estimate.

| case | 1F1S Δlog Z (spread) | 2F0S Δlog Z (spread) | **P(true set)** | step 6 P(true set) |
|---|---|---|---|---|
| low Bright | **−7.5** (0.05) | −7.2 (0.0) | **1.00** | 0.26 |
| low Bcentre | **−3.3** (0.04) | – | **0.98** | 0.00 |
| low Bleft | +9.3 (0.2) | −5.1 (0.2) | 0.00 | 0.00 |
| full Bright | +6.3 (0.3) | −6.8 (0.7) | 0.004 | 0.00 |
| full Bleft (hidden-press nonlinear run, s0, SMC) | −11.9 | **+74.0** | 0.00 (two forces) | 0.00 |
| full Bcentre (hidden-press nonlinear run, s0, SMC) | −15.2 | **+16.4** | 0.00 (two forces) | 0.00 |

- **Every bridge spread is below its margin.** Spreads are 0.0–0.7 nats against margins of 3.3–9.3.
- **The true set now wins at 10 N in Bright and Bcentre.** The stiff-support restriction removed the weak-spring explanation.
- **A stiff spurious support still wins in low Bleft (+9.3) and full Bright (+6.3).**

Gates:
- **10 N:** passes, as before; the support prior can only lower the support configurations.
- **30 N:** still fails. Reweighting the step-4 gate particles (2% of posterior mass falls in the allowed region) gives 0F1S about **+15.9 nats**. This is an estimate; the gate was not re-run.

## 2. Hidden-press nonlinear near-field term (full Bleft and Bcentre, seed 0)

- The term uses 9 bumps × 3 directions around the particle's force patch. Its time profile is the squared normalised posterior-mean resultant from the step-5 1F0S fit, i.e. a two-pass profile at case level.
- **Bcentre:** the two-force margin falls from +38 to **+16.4**. The resultant is still −23.1 N against −30 N.
- **Bleft:** the margin is unchanged at **+74**. The final force improves to −29.9 N [−32.0, −27.9], against −28.3 N before.
- **The two-force mode persists**, and the 30 N gate is not closed.

## 3. Planner with inflated pre-posterior

The new-press predictive now includes the unconditional shared discrepancy and the stiffness-field prior variance.

- **The predicted gains are now realistic in size.** D(x) is 3–4 nats for low Bright, where step 6 gave 27–37 nats, and 10–17 for full Bright.
- **Ranking of the window press (x = +0.05):**
  - full Bright: **ranked first** (D 16.9, against 14.0 for the next candidate);
  - low Bright: 5th of 8. The planner picks +0.03 (D 3.7), but all candidates lie within 2.8–3.7;
  - low Bcentre: 5th.
- **Validation against the executed probes fails.** For low Bright the expected posterior P(1F0S) after a probe, given 1F0S, is 0.49–0.54 for every candidate, both +0.03 and +0.05. The executed values were 0.29 and 0.97.
- The planner still cannot tell the decisive press from a weak one in low Bright.

## 4. Risk: dropping unobservable-patch particles

- The rule drops hidden-D1 particles with variance above 10× the weighted median. It **had no effect**: the results are identical to step 6, with hidden-D1 sd 33–497 mm and coverage 0.95–1.00.
- So the variance inflation is not confined to a few particles. It is probably the force amplitudes in unconstrained directions under the hierarchical scale prior. Not verified.
- **Brier versus the base rate is unchanged.**

| threshold | Brier | Brier of the base rate |
|---|---|---|
| 0.10 mm | 0.42 | 0.22 |
| 0.20 mm | 0.58 | 0.16 |
| 0.25 mm | 0.52 | 0.08 |
| 10% of predicted RMS | 0.44 | 0.14 |
| 20% of predicted RMS | 0.58 | 0.00 |

- D2 coverage is 0.81–0.95. D2 and hidden-D1 errors are unchanged: D2 0.04–0.22 mm, hidden D1 0.05–0.32 mm.

## 5. Compute

About 12 GPU hours:
- 8 restricted 1F1S runs, about 50 min each;
- 2 hidden nonlinear runs, about 2.5 h each;
- bridge, planner and re-analysis, about 1 h.

GPUs A and B only, at most 3 processes.

## 6. Next step

1. **Hidden-D1 risk.** The predictive sd is wrong by 2–3 orders of magnitude across all particles. Diagnose the force-conditional covariance, likely the tangential amplitude components or the τ prior, before any further risk work.
2. **Remaining wrong roles.** A stiff support wins in low Bleft and full Bright, and a second force at 30 N. Test whether a stiffness-field basis local to the support site absorbs the low-Bleft and full-Bright supports. At 30 N, a nonlinear forward model for the press region (second-order FEM) is probably needed.
3. **Planner:** use configuration-conditional pre-posteriors that include the shared discrepancy *conditioned on* the observed residuals, and validate against executed probes before trusting the ranking.
