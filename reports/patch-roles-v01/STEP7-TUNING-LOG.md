# Step 7 tuning log (development mode)

| item | choice | based on / outcome |
|---|---|---|
| support-role prior | support stiffness k in [1e4, 1e6] N/m (was [1e2, 1e6]); support centre not on the top (observed/pressed) face; evidence normalised by +0.336 nats per support | chosen after seeing (truth-informed, dev) that step-5 spurious supports were weak springs (median k 150-1000 N/m) |
| role runs | 1F1S re-sampled under the new prior (2048x12, seeds 0,1) for low Bright/Bleft/Bcentre and full Bright; 0F0S/1F0S/2F0S copied from step 5 (identical model) | bridge evidence (step6 method, leave-one-seed-out proposal) |
| 30 N gate with support prior | not re-run: estimated by reweighting step-4 gate particles (posterior mass of the allowed region 0.019 for 0F1S) -> 0F1S ~ +15.9 nats -> still fails; 10 N gate already passed (support prior can only lower 0F1S/0F2S) | reweighting |
| hidden-press nonlinear term | 9 bumps x 3 dirs around the particle's first force patch, time profile = (normalised posterior-mean vertical resultant of step-5 1F0S s0, 64 particles)^2, prior shared with commanded term; with the support prior; full Bleft/Bcentre seed 0 only, SMC evidence (no bridge) | a priori |
| planner | step-6 objective with the new-press predictive inflated by the unconditional shared discrepancy (c^2 I + d^2 SE) and the stiffness-field prior (sE^2 diag J J^T); prior odds from step-6 bridge posteriors | a priori |
| hidden-D1 particle dropping | drop particles with mean force-conditional variance > 10x weighted median | had NO effect (results identical to step 6): the inflation is not confined to a minority of particles |
