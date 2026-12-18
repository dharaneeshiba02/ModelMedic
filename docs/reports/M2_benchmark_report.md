# ModelMedic — Milestone 2 Benchmark Report

## Provenance
- **Parquet file:** `benchmark_runs_medium.parquet`
- **SHA-256:** `c8ac66e1b1576904b1882daa70700264983e36f0fa902a66102fb2f37b3edf28`
- **Last modified (UTC):** `2026-12-07T08:31:07+00:00`
- **Seed:** `42`
- **Git commit:** `7bccb1e`
- **Scenario count:** `99`
- **Policies:** `do_nothing`, `fixed_playbook`, `random`, `smart`, `smart@0.01`, `try_everything`

## Overview & Methodology
- **Scenarios evaluated:** `99` end-to-end scenarios across `5` model families (`hist_gbm`, `lightgbm`, `logreg`, `random_forest`, `xgboost`), `3` datasets (`synth_binary_subpop`, `synth_credit_tabular`, `synth_multiclass_subpop`; synthetic target `20,000` rows), and `50/15/20/15` split.
- **Resampling & Evaluation:** `500`-resample paired/percentile bootstrap `95%` confidence intervals for scenario summaries; G1 Verifier accept gates used `verifier_bootstrap_resamples=100` (vs `verifier_bootstrap_resamples=200` in the separate D2 calibration study). `TEST` split is evaluated strictly for reporting.

## (a) Detector Power & False-Positive Rates
- _Separate calibration study (not part of the `99`-scenario G1 benchmark): `date=2026-12-03 to 2026-12-04`, `verifier_bootstrap_resamples=200`, source=`docs/reports/data/calibration_runs/d1_subgroup_b1b_clean_fp.json (sha256: 13598670246402181268535045378336d6016557b084118faf431541bac3c511); docs/reports/data/calibration_runs/d1_noise_b2_clean_fp.json (sha256: 403cd457776660ff90838dba43ddcfa3674e17ba51eb3bc99aa409085afcbb70); docs/reports/data/calibration_runs/d1_noise_c3b_asymmetric_power.json (sha256: 764456f9bc0b954e7a1d673a88231d5ef88b30feb4b4fad0a26066f5da04e25f); docs/reports/data/calibration_runs/d1_shift_c4b_tilt_power_fp.json (sha256: d4df2e5d2a2442dee7f73a972d8fa090047bd13264debbed8e0b7db6da92ff16)`, tests: `tests/test_subgroup_detector.py::test_b1b_clean_false_positive_rate_binned_and_capped_over_50_seeds`, `tests/test_noise_detector.py::test_noise_detector_false_positive_rate_across_20_clean_seeds`, `tests/test_shift_blackbox_repairs.py::test_c4b_fair_evaluation_mean_scale_vs_tilt`, `src/modelmedic/detectors/scoring.py`._
| Detector | Targeted Power | Clean FP Rate (Calibration Study) | Notes |
| --- | --- | --- | --- |
| `subgroup_detector` | 100.0% (realized drop >= 0.10; 66/69 = 95.7% at gap > 0.05) | 0/50 (0.0%, B1b 50-seed; 1/156 = 0.6% B5b grid) | Bonferroni over all eligible groups; quantile binning on numeric sensitive features. |
| `noise_detector` | 100.0% (30/30 at >=20% injected noise) | 0/20 (0.0%, B2 20-seed; 3/156 = 1.9% B5b grid) | 5-fold OOF confident learning; flagged G1 misspecified logreg errors as suspect labels. |
| `shift_detector` | 95.3% (41/43 on data_shift_tilt, Wilson [84.5%, 98.7%]) | 0/43 (0.0%, Wilson [0.0%, 8.2%]) | Feature-only PSI + KS/chi2 + domain classifier; zero clean false alarms. |


## (b) Verifier Calibration
- _Separate calibration study (not part of the `99`-scenario G1 benchmark): Measured (artifact-backed); `date=2026-12-05`, `verifier_bootstrap_resamples=200` (vs `100` in G1), source=`docs/reports/data/calibration_runs/d2_verifier_calibration.json (sha256: 87b140b1bb2894ea62d536eebfe3e9a80d56c4c0e9c5298dff9db1438e81bb4d) + docs/reports/data/calibration_runs/d2_power_vs_vault_size.json (sha256: 558db717207b4f8d60835a9a02e7810e2a103ce932f20632f419e39571f27873)`, tests: `tests/test_verifier.py::test_d_verifier_calibration_and_winners_curse`, `tests/test_verifier.py::test_d2_power_vs_vault_size`._
| Check | Measured (artifact-backed) | 95% Wilson CI |
| --- | --- | --- |
| False Accept Rate (`105` negatives) | 0/105 (`0.0%`) | `[0.0%, 3.5%]` |
| Winner's Curse (`108` best-of-10) | 0/108 (`0.0%`) | `[0.0%, 3.4%]` |
| Power at `10%` holdout (`60/15/10/15`) | Noise `10.0%` (`3/30`), Subgroup `6.7%` (`2/30`) | Noise `[3.5%, 25.6%]`, Subgroup `[1.8%, 21.3%]` |
| Power at `20%` holdout (`50/15/20/15`) | Noise `33.3%` (`10/30`), Subgroup `20.0%` (`6/30`) | Noise `[19.2%, 51.2%]`, Subgroup `[9.5%, 37.3%]` |
| Power at `30%` holdout (`45/15/30/10`) | Noise `30.0%` (`9/30`), Subgroup `6.7%` (`2/30`) | Noise `[16.7%, 47.9%]`, Subgroup `[1.8%, 21.3%]` |


## (c) Group G1 End-to-End Pipeline Results
| Policy | N | Accepted | Accept Rate [95% CI] | Mean Final Gain [95% CI] | Targeted TEST+ Share [Wilson 95% CI] | Accepted Targeted TEST Gain [95% CI] | Accepted Overall TEST Gain [95% CI] | Clean Needless | Mean Attempts | Mean Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `do_nothing` | 99 | 0 | 0.0% `[0.0%, 0.0%]` | +0.0000 `[+0.0000, +0.0000]` | 0.0% `[0.0%, 0.0%]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | 0.0% | 0.00 | 0.00 |
| `fixed_playbook` | 99 | 25 | 25.3% `[17.2%, 33.3%]` | +0.0214 `[+0.0135, +0.0299]` | 96.0% `[80.5%, 99.3%]` | +0.0766 `[+0.0600, +0.0958]` | +0.0775 `[+0.0576, +0.0974]` | 20.0% | 2.23 | 4.13 |
| `random` | 99 | 14 | 14.1% `[7.1%, 21.2%]` | +0.0087 `[+0.0041, +0.0149]` | 100.0% `[78.5%, 100.0%]` | +0.0510 `[+0.0317, +0.0741]` | +0.0480 `[+0.0279, +0.0737]` | 20.0% | 1.84 | 3.39 |
| `smart` | 99 | 21 | 21.2% `[12.1%, 29.3%]` | +0.0161 `[+0.0089, +0.0230]` | 100.0% `[84.5%, 100.0%]` | +0.0744 `[+0.0551, +0.1000]` | +0.0741 `[+0.0526, +0.0974]` | 20.0% | 2.24 | 3.80 |
| `smart@0.01` | 99 | 18 | 18.2% `[11.1%, 25.2%]` | +0.0143 `[+0.0075, +0.0224]` | 100.0% `[82.4%, 100.0%]` | +0.0810 `[+0.0568, +0.1053]` | +0.0807 `[+0.0567, +0.1051]` | 20.0% | 2.24 | 3.69 |
| `try_everything` | 99 | 24 | 24.2% `[16.2%, 32.3%]` | +0.0217 `[+0.0140, +0.0304]` | 95.8% `[79.8%, 99.3%]` | +0.0862 `[+0.0687, +0.1029]` | +0.0857 `[+0.0673, +0.1035]` | 20.0% | 2.24 | 3.68 |

### Accept Rates by Scenario Stratum
Injected failures contain `69` scenarios: `noise` `28`, `shift` `28`, `subgroup` `13`.
| Policy | All 99 | Injected 69 | Clean 30 | Clean false alarms | Clean false accepts |
| --- | --- | --- | --- | --- | --- |
| `do_nothing` | 0/99 (0.0%) | 0/69 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) |
| `fixed_playbook` | 25/99 (25.3%) | 24/69 (34.8%) | 1/30 (3.3%) | 6/30 (20.0%) | 1/30 (3.3%) |
| `random` | 14/99 (14.1%) | 14/69 (20.3%) | 0/30 (0.0%) | 6/30 (20.0%) | 0/30 (0.0%) |
| `smart` | 21/99 (21.2%) | 21/69 (30.4%) | 0/30 (0.0%) | 6/30 (20.0%) | 0/30 (0.0%) |
| `smart@0.01` | 18/99 (18.2%) | 18/69 (26.1%) | 0/30 (0.0%) | 6/30 (20.0%) | 0/30 (0.0%) |
| `try_everything` | 24/99 (24.2%) | 24/69 (34.8%) | 0/30 (0.0%) | 6/30 (20.0%) | 0/30 (0.0%) |


### Clean False-Alarm Rate by Model Specification (`n=30` clean scenarios, policy `fixed_playbook`)
| Stratum | N | Clean False Alarms [Wilson 95% CI] | Clean False Accepts [Wilson 95% CI] |
| --- | --- | --- | --- |
| `clean, well-specified` | 26 | `2/26` (7.7%) `[2.1%, 24.1%]` | `0/26` (0.0%) `[0.0%, 12.9%]` |
| `clean, misspecified` | 4 | `4/4` (100.0%) `[51.0%, 100.0%]` | `1/4` (25.0%) `[4.6%, 69.9%]` |
| **Total clean** | 30 | `6/30` (20.0%) `[9.5%, 37.3%]` | `1/30` (3.3%) `[0.6%, 16.7%]` |

### Small-Data Stratum vs Powered Datasets
| Dataset Stratum | Policy | N | Accepted (Rate) | Mean Final Gain |
| --- | --- | --- | --- | --- |
| Small-data (`synth_credit_tabular`) | `fixed_playbook` | 41 | 9 (22.0%) | +0.0189 |
| Small-data (`synth_credit_tabular`) | `random` | 41 | 6 (14.6%) | +0.0126 |
| Small-data (`synth_credit_tabular`) | `smart` | 41 | 9 (22.0%) | +0.0153 |
| Small-data (`synth_credit_tabular`) | `smart@0.01` | 41 | 5 (12.2%) | +0.0108 |
| Small-data (`synth_credit_tabular`) | `try_everything` | 41 | 9 (22.0%) | +0.0189 |
| Powered datasets | `fixed_playbook` | 58 | 16 (27.6%) | +0.0231 |
| Powered datasets | `random` | 58 | 8 (13.8%) | +0.0059 |
| Powered datasets | `smart` | 58 | 12 (20.7%) | +0.0167 |
| Powered datasets | `smart@0.01` | 58 | 13 (22.4%) | +0.0169 |
| Powered datasets | `try_everything` | 58 | 15 (25.9%) | +0.0236 |

- `fixed_playbook_v2`: **not yet run** (not present in this Parquet).
- `synth_credit_tabular_10k` (`>=10,000`-row extra stratum): **not yet run** (opt-in via `scripts/run_benchmark.py --include-10k`).

## Why 25/99
- Decomposition from `modelmedic.benchmark.outcome_classification` / `scripts/why_25_of_99.py` on `benchmark_runs_medium.parquet` (`N=99` scenarios; classes: **(a)** bug, **(b)** repair/routing weakness, **(c)** benchmark-design issue, **(d)** Verifier calibrated as designed):
| Cause / Outcome | `fixed_playbook` | `try_everything` | Holdout Gain Range | Class & Root Explanation |
| --- | --- | --- | --- | --- |
| ACCEPTED | 25 | 24 | `[+0.0207, +0.1862]` | Verified & awaiting approval (`shift` 16, `noise` 6, `subgroup` 2, `clean` 1) |
| No failure detected | 25 | 25 | — | **(c)/(d)** `24/30` clean scenarios rightly skipped; `1` materialized failure(s) skipped on full VAL. |
| B2: gain < margin & CI includes 0 | 15 | 18 | `[-0.0476, +0.0058]` | **(b)** Playbook spent budget on sub-optimal repair or **(c)/(d)** model tolerant to mild noise. |
| B4: gain too small & harm > tol | 10 | 10 | `[-0.0357, +0.0182]` | **(c)** Out-of-support feature shift or misspecification unrepairable within harm limit; **(d)** harm guard. |
| B2b: gain >= margin but CI includes 0 | 8 | 8 | `[+0.0110, +0.0562]` | **(c)** `8/8` on small-sample dataset (`synth_credit_tabular`) -> wide bootstrap CIs; **(d)** calibrated CI rule. |
| B3: harm elsewhere > tol | 7 | 7 | `[+0.0123, +0.1532]` | **(b)** Aggressive group weighting harmed non-target groups; **(c)** misspecified linear baseline. |
| A: no VAL improvement | 6 | 6 | — | **(c)/(d)** Mild noise / unrecoverable shift; holdout not read. |
| Critic veto / B2c (< margin) | 3 | 1 | `[+0.0000, +0.0097]` | **(b)** Critic veto on validation before trying later repair or gain just below margin. |

### Paired Differences
| Comparison | N | Diff Final Gain [95% CI] | Diff Accept Rate [95% CI] | Diff TEST Gain [95% CI] | Verdict |
| --- | --- | --- | --- | --- | --- |
| `smart_vs_fixed_playbook` | 99 | -0.0053 `[-0.0098, -0.0009]` | -0.0404 `[-0.1111, +0.0303]` | -0.0023 `[-0.0080, +0.0031]` | **loss** |
| `smart_vs_random` | 99 | +0.0074 `[+0.0009, +0.0139]` | +0.0707 `[+0.0000, +0.1414]` | +0.0077 `[+0.0006, +0.0157]` | **win** |
| `smart@0.01_vs_fixed_playbook` | 99 | -0.0070 `[-0.0126, -0.0020]` | -0.0707 `[-0.1414, +0.0000]` | -0.0027 `[-0.0086, +0.0028]` | **loss** |
| `smart@0.01_vs_random` | 99 | +0.0057 `[-0.0003, +0.0119]` | +0.0404 `[-0.0303, +0.1010]` | +0.0072 `[+0.0002, +0.0154]` | **tie** |

- **Variability caveat:** Borderline policies (random, smart@0.01) varied by +/-1 scenario between reruns of the same seed (random 15 vs 14, smart@0.01 19 vs 18), consistent with n_jobs-sensitive model fitting.

## (d) Offline Chooser LODO & LOFO Generalization
- _Separate offline E-c study (`150` scenarios, `20000` rows, `50/15/20/15` split, `eval_bootstrap_resamples=500`, `verifier_bootstrap_resamples=200`, `source=data/chooser_eval_medium_summary.json (sha256: f256e1ce0a41fa5d5c9589680dc22527d62f56696d32cef6846f74b8ae8e2311)`)._
- **`random` (`n=45`):** `linucb` mean gain `+0.0016` (`[+0.0000, +0.0049]`) vs `fixed_playbook` (`+0.0000`), `try_everything` (`+0.0016`); needless-repair rate `0.844`.
- **`leave_one_dataset_out` (`n=150`):** `linucb` mean gain `+0.0008` (`[+0.0000, +0.0025]`) vs `fixed_playbook` (`+0.0006`), `try_everything` (`+0.0018`); needless-repair rate `0.760`.
- **`leave_one_family_out` (`n=150`):** `linucb` mean gain `+0.0014` (`[+0.0000, +0.0035]`) vs `fixed_playbook` (`+0.0006`), `try_everything` (`+0.0018`); needless-repair rate `0.760`.

## (e) Scaling Curves
Measured at 1k, 10k, 100k rows on one laptop (`1.49 s` (`1k`), `1.76 s` (`10k`), `3.16 s` (`100k`) full-pipeline medians; `3` repeats, warm-up excluded=`True`): wall time stayed within 1.49–3.16 s and process resident memory rose from 382.1 to 727.7 MB (measured in one process, includes earlier runs). Several stages are capped, so this does not show how the system scales beyond 100k.
- Optional `1,000,000`-row run (`--include-1m`) was not run.
- **Machine:** AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD (6 physical / 12 logical cores) | RAM `7.35 GB` | pre-run CPU `10.2%` (`idle`) | repeats=`3`, warm-up excluded=`True`
| Rows | Stage | File (MB) | Input Scope / Cap | Median Wall (s) | Min–Max Wall (s) | Peak RSS (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| 1000 | `diagnostics` | 0.03 | 1.000 (<= 20,000/split; SHAP 1,000, perm 2,000) | 0.095 | [0.095, 0.101] | 382.2 |
| 1000 | `full_pipeline` | 0.03 | mixed (per-stage caps) | 1.494 | [1.452, 1.558] | 386.6 |
| 1000 | `noise_detector` | 0.03 | 1.000 (<= 20,000/split) | 0.070 | [0.070, 0.074] | 382.2 |
| 1000 | `noise_repair` | 0.03 | 1.000 (<= 50,000/split) | 0.028 | [0.027, 0.033] | 382.5 |
| 1000 | `refit_repair` | 0.03 | 1.000 (<= 50,000/split) | 0.137 | [0.135, 0.144] | 382.6 |
| 1000 | `shift_detector` | 0.03 | 1.000 (<= 20,000/split; AUC 3,000/split) | 0.608 | [0.587, 0.652] | 382.4 |
| 1000 | `split` | 0.03 | 1.000 (uncapped) | 0.040 | [0.037, 0.041] | 382.1 |
| 1000 | `subgroup_detector` | 0.03 | 1.000 (<= 20,000/split) | 0.021 | [0.021, 0.021] | 382.2 |
| 1000 | `threshold_repair` | 0.03 | 1.000 (<= 50,000/split) | 0.090 | [0.086, 0.099] | 382.8 |
| 1000 | `verifier` | 0.03 | 1.000 of holdout (20% of rows) | 0.089 | [0.086, 0.090] | 382.8 |
| 10000 | `diagnostics` | 0.25 | 1.000 (<= 20,000/split; SHAP 1,000, perm 2,000) | 0.113 | [0.108, 0.121] | 414.6 |
| 10000 | `full_pipeline` | 0.25 | mixed (per-stage caps) | 1.762 | [1.741, 1.816] | 428.5 |
| 10000 | `noise_detector` | 0.25 | 1.000 (<= 20,000/split) | 0.080 | [0.078, 0.110] | 414.1 |
| 10000 | `noise_repair` | 0.25 | 1.000 (<= 50,000/split) | 0.032 | [0.030, 0.032] | 414.8 |
| 10000 | `refit_repair` | 0.25 | 1.000 (<= 50,000/split) | 0.149 | [0.146, 0.150] | 415.3 |
| 10000 | `shift_detector` | 0.25 | 1.000 (<= 20,000/split; AUC 3,000/split) | 0.818 | [0.782, 0.891] | 414.7 |
| 10000 | `split` | 0.25 | 1.000 (uncapped) | 0.048 | [0.043, 0.051] | 413.8 |
| 10000 | `subgroup_detector` | 0.25 | 1.000 (<= 20,000/split) | 0.024 | [0.023, 0.028] | 414.0 |
| 10000 | `threshold_repair` | 0.25 | 1.000 (<= 50,000/split) | 0.092 | [0.091, 0.096] | 415.2 |
| 10000 | `verifier` | 0.25 | 1.000 of holdout (20% of rows) | 0.111 | [0.109, 0.137] | 428.0 |
| 100000 | `diagnostics` | 2.46 | <= 20,000/split; SHAP 1,000, perm 2,000 | 0.253 | [0.252, 0.263] | 556.7 |
| 100000 | `full_pipeline` | 2.46 | mixed (per-stage caps) | 3.162 | [3.067, 3.176] | 691.4 |
| 100000 | `noise_detector` | 2.46 | <= 20,000/split | 0.132 | [0.122, 0.142] | 551.4 |
| 100000 | `noise_repair` | 2.46 | <= 50,000/split | 0.054 | [0.052, 0.057] | 558.8 |
| 100000 | `refit_repair` | 2.46 | <= 50,000/split | 0.360 | [0.358, 0.368] | 560.1 |
| 100000 | `shift_detector` | 2.46 | <= 20,000/split; AUC 3,000/split | 0.924 | [0.907, 1.062] | 556.8 |
| 100000 | `split` | 2.46 | 1.000 (uncapped) | 0.065 | [0.062, 0.076] | 544.9 |
| 100000 | `subgroup_detector` | 2.46 | <= 20,000/split | 0.049 | [0.049, 0.055] | 548.1 |
| 100000 | `threshold_repair` | 2.46 | <= 50,000/split | 0.146 | [0.145, 0.149] | 560.0 |
| 100000 | `verifier` | 2.46 | 1.000 of holdout (20% of rows) | 0.311 | [0.308, 0.314] | 727.7 |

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
1. **Learned chooser vs fixed playbook:** On the `99`-scenario G1 benchmark, `smart` vs `random` was `+0.0074` (`[+0.0009, +0.0139]` — **win**), while `smart` vs `fixed_playbook` was `-0.0053` (`[-0.0098, -0.0009]` — **loss**).
2. **Clean false alarms & model misspecification:** On `clean, misspecified` runs (`n=4`), clean false alarms occurred in `4/4` (`100.0%`, Wilson `[51.0%, 100.0%]`), vs `2/26` (`7.7%`, Wilson `[2.1%, 24.1%]`) on `clean, well-specified` runs (`n=26`).
3. **Subgroup scenarios rarely materialize for boosted models:** Only `13` subgroup scenarios materialized across models: `hist_gbm` (`1/12 = 8.3%`), `lightgbm` (`1/12 = 8.3%`), `xgboost` (`2/12 = 16.7%`), `random_forest` (`3/12 = 25.0%`), `logreg` (`6/7 = 85.7%`).
4. **Quota shortfalls (`6` per `family x model`):** `noise` (`logreg` `5/6`, `random_forest` `5/6`); `shift` (`logreg` `5/6`, `hist_gbm` `5/6`); `subgroup` (`random_forest` `3/6`, `hist_gbm` `1/6`, `xgboost` `2/6`, `lightgbm` `1/6`).
5. **Out-of-support feature shift:** `mean_scale` shifts outside training support cannot be repaired by importance reweighting or thresholds without labeled recent data.
6. **S1-type model misspecification:** Linear `logreg` cannot fit opposite slopes across two subgroups simultaneously within `2.0%` majority-group harm, and ModelMedic has no model-family-switch repair yet.
7. **Small holdout size power (separate D2 study):** At `10%` holdout, Verifier TAR was `6.7%–10.0%` (improving to `20.0%–33.3%` at `20%` holdout).
8. **Setting-sensitive borderline variability:** Borderline policies (random, smart@0.01) varied by +/-1 scenario between reruns of the same seed (random 15 vs 14, smart@0.01 19 vs 18), consistent with n_jobs-sensitive model fitting.
9. **Row-based splits:** Splits are by row, so duplicate or entity-linked records can cross split boundaries; group-aware splitting is planned for Milestone 3.

## Charts
- Generated `4` chart(s): `detector_power_fp.png`, `verifier_calibration.png`, `g1_e2e_outcomes.png`, `scaling_curves.png`

## Appendix: Effective Benchmark Settings
- Benchmark configuration: `repair_isolation="inproc"`, `verifier_bootstrap_resamples=100` (vs calibration default `200`), `chooser_max_attempts=3`, `detector_min_group_size=30`, `benchmark_seed=42`.
```json
{
  "benchmark_seed": 42,
  "chooser_algorithm": "linucb",
  "chooser_alpha": 1.0,
  "chooser_grid_rows": 20000,
  "chooser_grid_size": "small",
  "chooser_harm_weight": 1.0,
  "chooser_max_attempts": 3,
  "chooser_min_expected_gain": 0.0,
  "chooser_policy": "smart",
  "chooser_reward_clip": 1.0,
  "chooser_ridge_lambda": 1.0,
  "chooser_thompson_noise_std": 0.1,
  "chooser_time_ref_sec": 30.0,
  "chooser_time_weight": 0.05,
  "chooser_weights_path": null,
  "detector_max_groups": 20,
  "detector_min_group_size": 30,
  "detector_noise_conf_threshold": 0.75,
  "detector_noise_kfold": 5,
  "detector_noise_max_suspects": 1000,
  "detector_noise_rate_threshold": 0.025,
  "detector_perm_max_rows": 2000,
  "detector_perm_repeats": 5,
  "detector_sample_rows": 20000,
  "detector_scoring_full_grid": false,
  "detector_scoring_time_budget_sec": 300.0,
  "detector_shap_max_rows": 1000,
  "detector_shift_alpha": 0.05,
  "detector_shift_auc_threshold": 0.65,
  "detector_shift_missing_gap_threshold": 0.05,
  "detector_shift_n_bins": 10,
  "detector_shift_prior_gap_threshold": 0.05,
  "detector_shift_psi_threshold": 0.2,
  "detector_subgroup_gap_threshold": 0.05,
  "detector_subgroup_max_resamples": 2000,
  "detector_subgroup_n_bins": 4,
  "detector_subgroup_pairwise": false,
  "detector_subgroup_underrep_ratio": 0.5,
  "n_jobs": 1,
  "random_seed": 42,
  "repair_isolation": "inproc",
  "repair_max_attempts": 3,
  "repair_max_drop_fraction": 0.3,
  "repair_min_ess_fraction": 0.1,
  "repair_relabel_conf_threshold": 0.9,
  "repair_sample_rows": 50000,
  "repair_threshold_min_val_rows": 0,
  "repair_time_limit_sec": 120.0,
  "split_ratios": [
    0.5,
    0.15,
    0.2,
    0.15
  ],
  "stop_patience": 3,
  "stop_target_metric_value": 0.95,
  "stop_time_cap_sec": 1800.0,
  "verifier_bootstrap_resamples": 100,
  "verifier_harm_mode": "point",
  "verifier_max_harm_tolerance": 0.02,
  "verifier_min_gain_margin": 0.01
}
```
