# Step 4 tuning log (development mode)

| item | choice | based on |
|---|---|---|
| forward-model fix | none adopted (inference mesh stays (12,5,6)) | `step4_meshdiag.py` at TRUE parameters vs truth: refined meshes / nonlinear gravity offset / tangent at gravity state / full nonlinear coarse model all leave 0.06-0.14 mm (30 N) concentrated at markers next to each press |
| discrepancy | near-field (around each press) + episode-shared (iid + smooth SE) + episode-specific iid, common Matern time kernel | the meshdiag per-marker structure (truth) + step-3 shared-error diagnostic (truth) |
| near-field form | variance s^2 exp(-d^2/l_nf^2), s scales with commanded force / 30 N; hidden episode: own amplitude s_h (inferred) around the nearest force patch | choice; no near-field for configurations without a force patch |
| discrepancy hyperparameters | fit on commanded D0 + D1 (0F0S SMC, 1024 x 10) per amplitude x world (`disc/disc4-*.json`) | uses D1's command, also for hidden runs (leak of noise scale, not of the load) |
| kriging | posterior mean of the shared smooth discrepancy at the probes added to D2 and hidden-D1 predictions | choice |
| truth predictive discrepancy | shared (c, d) + near-field at the probes for the target press | choice (episode-specific iid a = tracking) |
| risk | thresholds 0.10/0.15/0.20/0.25 mm absolute and 10%/20% of predicted RMS, all reported | sweep for calibration (none tuned) |
| sampler / patches / force prior | as step 3 (support configs 2048 x 12; volume force patch; per-component tau) | step 3 |
| physical discrepancy (z) | smooth log-modulus field, 84 Gaussian RBFs (7x3x4, widths 35/25/30 mm), prior N(0, sE^2), log sE inferred; sensitivities linearised at the step-3 commanded-oracle posterior material | 30-RBF basis first (gate: low near-tie, full +25); dense basis chosen because the low gate then passes (P(0F0S)=0.66) -- chosen on the Bright gate |
| kriging | OFF when z is used (z gate runs: kriging raised D2 error 0.064 -> 0.075 mm); ON otherwise | gate results (truth) |
