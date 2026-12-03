# Step 6 tuning log (development mode)

| item | choice | based on / outcome |
|---|---|---|
| evidence estimator | bridge sampling (Meng-Wong iterative) on step-5 SMC particles; proposal = 8-component GMM in logit-unit space fitted on the OTHER seeds' particles + 10% broad Gaussian (4x cov); 16384 proposal draws | v1 (GMM on half of the same seed, K=4) gave 1F1S proposal ESS ~2-7 and a 4-nat spread -> replaced (v1 kept in logs/bridge-v1.log) |
| bridge outlier rule | estimates with |bridge - SMC| > 30 nats rejected (one: low-Bcentre 2F0S s1 = 40691, numerical failure) | post-hoc |
| nonlinear near-field term | 9 RBF bumps (0/+-25 mm, width 20 mm) x 3 directions per commanded episode, time profile (F(t)/30 N)^2, prior N(0, s_nl^2), log s_nl in [ln 1e-6, ln 1e-3] inferred | chosen a priori; 30 N gate: 0F0S +22 nats vs step 4, 0F1S still +18.7 -> fails; 0F2S not run |
| 30 N gate with nonlinear near-field term | 0F0S 23676.05, 0F1S +18.7 -> still fails; 0F2S not run (stopped, outcome decided) | gate |
| planner | expected Bayes factor D(x) = E[log BF01 | 1F0S] - E[log BF01 | 1F1S], 2048 particles per config (3 seeds pooled), 256 stratified draws per config; candidate known-load responses only (z-field shift and shared discrepancy with observed episodes ignored) | a priori |
| predictive scale | kappa_amp = rms z over 6 held-out commanded predictions (D0->D1, D1->D0 x 3 worlds): low 0.54, full 0.99 | calibration episodes only |
| unobservable-patch downweighting | hidden-D1 particles with mean force-conditional variance above the weighted 90% quantile get weight x cap/var | a priori; insufficient (sd still 30-500 mm) |
