# Fitted QuakeLiq model

`quakeliq_hbm_20260707.rds` is the final five-predictor hierarchical Bayesian model used by QuakeLiq.

- File size: 49,821,695 bytes (47.51 MiB)
- SHA-256: `7e2fff2cf5b7476d71d380a3dabee91540de43e13345b34ada5e0f068d91ee0f`
- Training rows stored in the fit: 64,979
- Family: Bernoulli with logit link
- brms version stored in the fit: 2.23.0
- rstan / StanHeaders versions stored in the fit: 2.32.6 / 2.32.7

Formula:

```r
is_liq | weights(case_weight) ~
  0 + inventory_group + LC100 +
  t2(PGV, GWTD, k = c(6, 6)) +
  s(LPI, k = 6) +
  s(Dist2Water, k = 6) +
  (0 + complete_event_re | event_complete_id) +
  (0 + incomplete_event_re | event_incomplete_id)
```

For a new earthquake, QuakeLiq uses the complete-inventory baseline and samples one complete-event random offset per posterior draw. The same offset is applied to every map cell in that draw.

The release copy removes machine-specific cache and temporary Stan paths; posterior draws and model contents are unchanged.
