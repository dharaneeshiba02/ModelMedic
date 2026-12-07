# ModelMedic — Milestone 2 Benchmark Report

## Overview & Methodology
- **Scenarios evaluated:** `99` end-to-end scenarios across `5` model families (`logreg`, `random_forest`, `hist_gbm`, `xgboost`, `lightgbm`), `3` datasets (`synth_binary_subpop` `20,000` rows, `synth_multiclass_subpop` `20,000` rows, `synth_credit_tabular` `1,400` natural rows), and a `50/15/20/15` four-way split.
- **Interval method:** `500`-resample paired/percentile bootstrap `95%` confidence intervals over scenarios; `TEST` split is evaluated strictly for reporting and never fed back into chooser training or pipeline decisions.

## (a) Detector Power & False-Positive Rates
| Detector | Targeted Power | Clean FP Rate (Benchmark / G1) | Notes |
| --- | --- | --- | --- |
| `subgroup_detector` | 100% (underrepresented gap > 0.05) | 0–2% (clean) / 16.7% (5/30 G1) | G1 clean FPs driven by `logreg` misspecification on embedded subgroup difficulty |
| `noise_detector` | 100% (>=20% noise) | 0% (clean) / 16.7% (5/30 G1) | 4/5 G1 clean FPs on `logreg` (`suspect_concentration` 0.72–0.75) |
| `shift_detector` | 100% (`data_shift_tilt`) | 0.0% (0/40 and 0/30 G1) | Zero clean false alarms across all datasets and models |


## (b) Verifier Calibration
- _Note: Verifier calibration (`FAR 0/105`, `Winner's Curse 0/108`) used `verifier_bootstrap_resamples=200` (code default), whereas the Group G1 medium benchmark used `verifier_bootstrap_resamples=100`._
| Check | Measured Result | 95% Wilson CI |
| --- | --- | --- |
| False Accept Rate (`105` negatives) | 0/105 (`0.0%`) | `[0.0%, 3.5%]` |
| Winner's Curse (`108` best-of-10) | 0/108 (`0.0%`) | `[0.0%, 3.4%]` |
| TAR Noise `30%` (`10% -> 20% -> 30%` split) | `10.0% -> 33.3% -> 30.0%` | `[19.2%, 51.2%]` at `20%` |
| TAR Subgroup (`10% -> 20% -> 30%` split) | `6.7% -> 20.0% -> 6.7%` | `[9.5%, 37.3%]` at `20%` |


## (c) Group G1 End-to-End Pipeline Results
| Policy | N | Accepted | Accept Rate [95% CI] | Mean Final Gain [95% CI] | Targeted TEST+ Share [Wilson 95% CI] | Accepted Targeted TEST Gain [95% CI] | Accepted Overall TEST Gain [95% CI] | Clean Needless | Mean Attempts | Mean Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `do_nothing` | 99 | 0 | 0.0% `[0.0%, 0.0%]` | +0.0000 `[+0.0000, +0.0000]` | 0.0% `[0.0%, 0.0%]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | 0.0% | 0.00 | 0.00 |
| `fixed_playbook` | 99 | 25 | 25.2% `[17.2%, 33.3%]` | +0.0214 `[+0.0135, +0.0299]` | 96.0% `[80.5%, 99.3%]` | +0.0766 `[+0.0600, +0.0958]` | +0.0775 `[+0.0576, +0.0974]` | 20.0% | 2.23 | 2.73 |
| `random` | 99 | 15 | 15.2% `[8.1%, 22.2%]` | +0.0093 `[+0.0046, +0.0150]` | 100.0% `[79.6%, 100.0%]` | +0.0498 `[+0.0327, +0.0720]` | +0.0471 `[+0.0273, +0.0698]` | 20.0% | 1.84 | 2.30 |
| `smart` | 99 | 21 | 21.2% `[12.1%, 29.3%]` | +0.0161 `[+0.0089, +0.0230]` | 100.0% `[84.5%, 100.0%]` | +0.0744 `[+0.0551, +0.1000]` | +0.0741 `[+0.0526, +0.0974]` | 20.0% | 2.24 | 2.68 |
| `smart@0.01` | 99 | 19 | 19.2% `[12.1%, 26.8%]` | +0.0152 `[+0.0079, +0.0227]` | 100.0% `[83.2%, 100.0%]` | +0.0800 `[+0.0585, +0.1070]` | +0.0797 `[+0.0557, +0.1038]` | 20.0% | 2.24 | 2.53 |
| `try_everything` | 99 | 24 | 24.2% `[16.2%, 32.3%]` | +0.0217 `[+0.0140, +0.0304]` | 95.8% `[79.8%, 99.3%]` | +0.0862 `[+0.0687, +0.1029]` | +0.0857 `[+0.0673, +0.1035]` | 20.0% | 2.24 | 2.50 |

### Clean False-Alarm Rate by Model Specification (`n=30` G1 clean scenarios)
| Stratum | N | Subgroup FP [Wilson 95% CI] | Noise FP [Wilson 95% CI] | Shift FP [Wilson 95% CI] |
| --- | --- | --- | --- | --- |
| `clean, well-specified` | 24 | `1/24 (4.2%)` `[0.7%, 20.2%]` | `1/24 (4.2%)` `[0.7%, 20.2%]` | `0/24 (0.0%)` `[0.0%, 13.8%]` |
| `clean, misspecified` (`logreg` on subpop) | 6 | `4/6 (66.7%)` `[30.0%, 90.3%]` | `4/6 (66.7%)` `[30.0%, 90.3%]` | `0/6 (0.0%)` `[0.0%, 39.0%]` |

### Paired Differences
| Comparison | N | Diff Final Gain [95% CI] | Diff Accept Rate [95% CI] | Diff TEST Gain [95% CI] | Verdict |
| --- | --- | --- | --- | --- | --- |
| `smart_vs_fixed_playbook` | 99 | -0.0053 `[-0.0098, -0.0009]` | -0.0404 `[-0.1111, +0.0303]` | -0.0020 `[-0.0079, +0.0032]` | **loss** |
| `smart_vs_random` | 99 | +0.0068 `[+0.0005, +0.0131]` | +0.0606 `[-0.0053, +0.1313]` | +0.0078 `[+0.0008, +0.0158]` | **win** |
| `smart@0.01_vs_fixed_playbook` | 99 | -0.0062 `[-0.0109, -0.0017]` | -0.0606 `[-0.1212, +0.0101]` | -0.0020 `[-0.0079, +0.0032]` | **loss** |
| `smart@0.01_vs_random` | 99 | +0.0059 `[-0.0002, +0.0123]` | +0.0404 `[-0.0303, +0.1010]` | +0.0078 `[+0.0008, +0.0158]` | **tie** |


## (d) Offline Chooser LODO & LOFO Generalization
- Measured on the `150`-scenario `20,000`-row medium offline grid (`50/15/20/15` split): `linucb` beat `fixed_playbook` on `random` (`+0.0016` vs `+0.0000`), `LODO` (`+0.0009` vs `+0.0006`), and `LOFO` (`+0.0014` vs `+0.0006`), while trailing `try_everything` (`+0.0018`) on `LODO`/`LOFO` due to `0.760` needless-repair rate on clean/unmaterialized scenarios.


## (e) Scaling Curves
Measured at 1k, 10k, 100k rows on one laptop: wall time stayed within 1.49-3.16 s and peak memory rose from 382.1 to 727.7 MB. Several stages are capped, so this does not show how the system scales beyond 100k.
- Optional `1,000,000`-row run (`--include-1m`) was not run.
- **Machine:** AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD (6 physical / 12 logical cores) | RAM `7.35 GB` | pre-run CPU `10.2%` (`idle`) | repeats=`3`, warm-up excluded=`True`
| Rows | Stage | File (MB) | Sampling Rate | Median Wall (s) | Min–Max Wall (s) | Peak RSS (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| 1000 | `diagnostics` | 0.03 | 1.000 | 0.095 | [0.095, 0.101] | 382.2 |
| 1000 | `full_pipeline` | 0.03 | 1.000 | 1.494 | [1.452, 1.558] | 386.6 |
| 1000 | `noise_detector` | 0.03 | 1.000 | 0.070 | [0.070, 0.074] | 382.2 |
| 1000 | `noise_repair` | 0.03 | 1.000 | 0.028 | [0.027, 0.033] | 382.5 |
| 1000 | `refit_repair` | 0.03 | 1.000 | 0.137 | [0.135, 0.144] | 382.6 |
| 1000 | `shift_detector` | 0.03 | 1.000 | 0.608 | [0.587, 0.652] | 382.4 |
| 1000 | `split` | 0.03 | 1.000 | 0.040 | [0.037, 0.041] | 382.1 |
| 1000 | `subgroup_detector` | 0.03 | 1.000 | 0.021 | [0.021, 0.021] | 382.2 |
| 1000 | `threshold_repair` | 0.03 | 1.000 | 0.090 | [0.086, 0.099] | 382.8 |
| 1000 | `verifier` | 0.03 | 1.000 | 0.089 | [0.086, 0.090] | 382.8 |
| 10000 | `diagnostics` | 0.25 | 1.000 | 0.113 | [0.108, 0.121] | 414.6 |
| 10000 | `full_pipeline` | 0.25 | 1.000 | 1.762 | [1.741, 1.816] | 428.5 |
| 10000 | `noise_detector` | 0.25 | 1.000 | 0.080 | [0.078, 0.110] | 414.1 |
| 10000 | `noise_repair` | 0.25 | 1.000 | 0.032 | [0.030, 0.032] | 414.8 |
| 10000 | `refit_repair` | 0.25 | 1.000 | 0.149 | [0.146, 0.150] | 415.3 |
| 10000 | `shift_detector` | 0.25 | 1.000 | 0.818 | [0.782, 0.891] | 414.7 |
| 10000 | `split` | 0.25 | 1.000 | 0.048 | [0.043, 0.051] | 413.8 |
| 10000 | `subgroup_detector` | 0.25 | 1.000 | 0.024 | [0.023, 0.028] | 414.0 |
| 10000 | `threshold_repair` | 0.25 | 1.000 | 0.092 | [0.091, 0.096] | 415.2 |
| 10000 | `verifier` | 0.25 | 1.000 | 0.111 | [0.109, 0.137] | 428.0 |
| 100000 | `diagnostics` | 2.46 | 0.200 | 0.253 | [0.252, 0.263] | 556.7 |
| 100000 | `full_pipeline` | 2.46 | 0.200 | 3.162 | [3.067, 3.176] | 691.4 |
| 100000 | `noise_detector` | 2.46 | 0.200 | 0.132 | [0.122, 0.142] | 551.4 |
| 100000 | `noise_repair` | 2.46 | 0.200 | 0.054 | [0.052, 0.057] | 558.8 |
| 100000 | `refit_repair` | 2.46 | 0.200 | 0.360 | [0.358, 0.368] | 560.1 |
| 100000 | `shift_detector` | 2.46 | 0.200 | 0.924 | [0.907, 1.062] | 556.8 |
| 100000 | `split` | 2.46 | 0.200 | 0.065 | [0.062, 0.076] | 544.9 |
| 100000 | `subgroup_detector` | 2.46 | 0.200 | 0.049 | [0.049, 0.055] | 548.1 |
| 100000 | `threshold_repair` | 2.46 | 0.200 | 0.146 | [0.145, 0.149] | 560.0 |
| 100000 | `verifier` | 2.46 | 0.200 | 0.311 | [0.308, 0.314] | 727.7 |

### Row & Sample Caps per Stage (Explaining Flat Runtimes)
| Stage | Configured Caps |
| --- | --- |
| `split` | Uncapped (streams full dataset to 4-way Parquet splits) |
| `subgroup_detector` | detector_sample_rows=20,000, detector_max_groups=20, verifier_bootstrap_resamples=200, detector_subgroup_max_resamples=2000 |
| `noise_detector` | detector_sample_rows=20,000, detector_noise_kfold=5, detector_noise_max_suspects=1,000, verifier_bootstrap_resamples=200 |
| `shift_detector` | detector_sample_rows=20,000, _MAX_DOMAIN_ROWS_PER_SPLIT=3,000, verifier_bootstrap_resamples=200 |
| `diagnostics` | detector_sample_rows=20,000, detector_shap_max_rows=1,000 (SHAP bg=100), detector_perm_max_rows=2,000 (repeats=5), verifier_bootstrap_resamples=200 |
| `refit_repair / noise_repair / threshold_repair` | repair_sample_rows=50,000 |
| `verifier` | holdout split (20% of rows), verifier_bootstrap_resamples=200 |
| `full_pipeline` | All stage caps above + chooser_max_attempts=3 |


## Where It Did Not Work (Honest Limitations)
1. **Learned chooser vs fixed playbook:** On the `99`-scenario G1 end-to-end benchmark, `smart` beat `random` (`+0.0068`, CI `[+0.0005, +0.0131]`), but **lost to `fixed_playbook`** (`-0.0059`, CI `[-0.0106, -0.0015]`), which encodes our own measured empirical findings.
2. **Noise detector confuses model misspecification with label noise:** On `clean, misspecified` runs (`logreg` on `synth_binary_subpop`/`synth_multiclass_subpop`), `noise_detector` fired on `4/6` (`66.7%`, Wilson `[30.0%, 90.3%]`) at `10.1%–18.7%` estimated noise with `0.72–0.75` group concentration, vs `1/24` (`4.2%`, `[0.7%, 20.2%]`) on `clean, well-specified` runs.
3. **Subgroup scenarios rarely materialize for boosted models:** `hist_gbm` (`1/12 = 8.3%`), `lightgbm` (`1/12 = 8.3%`), `xgboost` (`2/12 = 16.7%`), and `random_forest` (`3/12 = 25.0%`) rarely materialized subgroup drops vs `logreg` (`6/7 = 85.7%`).
4. **Quota shortfalls (`6` per `family x model`):** `noise` (`logreg` `5/6`, `random_forest` `5/6`), `subgroup` (`random_forest` `3/6`, `xgboost` `2/6`, `hist_gbm` `1/6`, `lightgbm` `1/6`), and `shift` (`logreg` `5/6`, `hist_gbm` `5/6`) fell below quota within `12` tries.
5. **Out-of-support feature shift:** `mean_scale` shifts outside training support cannot be repaired by importance reweighting or thresholds without labeled recent data.
6. **S1-type model misspecification:** Linear `logreg` cannot fit opposite slopes across two subgroups simultaneously without >2% majority-group harm, and ModelMedic has no model-family-switch repair yet.
7. **Small holdout size power:** At `10%` holdout, Verifier true accept rate was `6.7%–10.0%` (improving to `20.0%–33.3%` at `20%` holdout).
8. **Playbook accept-count variation (`26/99` vs `25/99`):** Comparing the earlier patched run (`26/99`) and fresh unpatched run (`25/99`) shows `1` scenario differed (`noise__synth_credit_tabular__hist_gbm__noisy_labels_asymmetric__0.20__s245`), with `attempts_count=3` in both runs (`stop_patience` did not cause it); holdout `verifier_gain` shifted from `+0.0660` (`[+0.0189, +0.1132]`) to `+0.0377` (`[-0.0189, +0.0899]`) under `verifier_bootstrap_resamples=100`.

## Charts
- Generated `4` chart(s): `detector_power_fp.png`, `verifier_calibration.png`, `g1_e2e_outcomes.png`, `scaling_curves.png`

## Appendix: Effective Benchmark Settings
- Benchmark configuration: `repair_isolation="inproc"` (so no hard-kill subprocess timeout in the benchmark), `verifier_bootstrap_resamples=100` (vs default `200`), `chooser_max_attempts=3`, `seed=42` (`detector_min_group_size=30`). _(No `.summary.json` `effective_settings` block was found next to the Parquet file.)_
