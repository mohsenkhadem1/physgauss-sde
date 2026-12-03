# Step 5 tuning log (development mode)

| item | choice | based on |
|---|---|---|
| stiffness basis 'topfine' | step-4 dense 84 RBFs + 65 RBFs at y=0.62 (13x5, widths 12/8/15 mm) | step-4 diagnosis: residual 30 N error sits at markers next to presses; full-Bright gate +19 nats with dense |
| no-overlap force prior | two force patches need |c1-c2| > h1+h2+5 mm | step-4 2F0S splits (Bleft, Bcentre 30 N) seen with truth |
| hidden configs | 0F0S,1F0S,1F1S,2F0S (support-only dropped) | step 4: support-only configs >= 1000 nats behind in all hidden runs |
| sampler | 3 seeds x 1024 x 10 per config; role posterior from seed-averaged evidence (log mean Z) | coordinator priority 1 |
| planner | J = risk(0.25 mm) + 1.0 * expected role-set entropy + 0.05 per probe | pre-set lambda = 1 |
| predictive calibration | kappa = z_rms of the commanded-D1 prediction from a D0-only fit (per case) scales the discrepancy predictive | held-out commanded episode (no truth beyond the D1 calibration episode) |
| basis used for reruns | step-4 dense (84) | topfine gate at 30 N still +21 nats (dense +19) and costs ~2x per evaluation |
| reuse | seeds 0,1 of 0F0S/1F0S/1F1S copied from step 4 (identical model for these configs; step-4 1F1S at 2048x12) | compute economy |
| 1F1S budget | 2048x12 (as step 4); a 1024x10 run gave log Z ~9-10 nats LOWER (full & low Bright s0) -> evidence bias, not just noise | kept as *-b1024x10 files |
| probe test | executed the planner's own choice (low Bright s0: press x=+0.03) and, for comparison, the window press x=+0.05 | planner decision5 |
| outcome: topfine gate | full Bright oracleK 0F1S +21.4 / 0F2S +12.8 nats -> gate still fails at 30 N | truth-free gate |
| outcome: evidence estimator | 1F1S at 1024x10 vs 2048x12 differs by -9..-10 nats (same seed); 2048x12 seed spread 3-19 nats | budget comparison |
| planner probe test | planner's own choice (x=+0.03, b1024 seed-0 posterior) executed: P(1F0S) 0.29; window press x=+0.05 (hand-picked, reused step-4 configs): 0.97 | executed truths |
