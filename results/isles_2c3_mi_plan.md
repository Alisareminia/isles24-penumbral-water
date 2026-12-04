# ISLES'24 TICI 2c vs 3: multiple-imputation analysis (plan written before running)

Written 2026-12-01, before any imputed result was seen.

**Why:** the complete-case model drops 30 of 97 TICI 2c/3 patients: 28 missing onset-to-recanalisation time and 3 missing NIHSS (one overlap). Multiple imputation keeps all 97 and keeps the full pre-specified adjustment.

**Analysis model (unchanged):** OLS, log penumbra lost (v3, DWI-covered) ~ is2c + log core + log hypoperfusion + age + NIHSS + onset-to-recanalisation; HC1 robust SEs.

**Imputation:** chained equations (statsmodels MICEData, predictive mean matching). The imputation model holds every analysis variable including the outcome and is2c, plus 3-month mRS as an auxiliary. 50 imputed datasets, 20 burn-in cycles, seed 2026. Pooled with Rubin's rules.

**Reporting:** the pooled ratio, 95% CI and P are reported whatever they show. The complete-case model (n = 67, P = 0.07) stays in the doc next to it. The n = 94 model without onset time is labelled post hoc.

## Addendum (2026-12-01, written before running): final infarct

The same method is applied, unchanged, to log final infarct volume (v3, DWI-covered; `l_final_cov_ml`) as the outcome. The imputation model is the same, with the outcome swapped, and so are the seed, number of imputations and pooling. The result is reported whatever it shows.
