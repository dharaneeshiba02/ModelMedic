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
| `fixed_playbook` | 99 | 26 | 26.3% `[18.2%, 34.3%]` | +0.0220 `[+0.0144, +0.0304]` | 96.2% `[81.1%, 99.3%]` | +0.0765 `[+0.0562, +0.0954]` | +0.0750 `[+0.0567, +0.0942]` | 20.0% | 2.23 | 2.98 |
| `random` | 99 | 15 | 15.2% `[8.1%, 22.2%]` | +0.0093 `[+0.0046, +0.0150]` | 100.0% `[79.6%, 100.0%]` | +0.0491 `[+0.0309, +0.0710]` | +0.0471 `[+0.0273, +0.0698]` | 20.0% | 1.84 | 2.45 |
| `smart` | 99 | 21 | 21.2% `[12.1%, 29.3%]` | +0.0161 `[+0.0089, +0.0230]` | 100.0% `[84.5%, 100.0%]` | +0.0741 `[+0.0545, +0.1000]` | +0.0741 `[+0.0526, +0.0974]` | 20.0% | 2.24 | 2.82 |
| `smart@0.01` | 99 | 19 | 19.2% `[12.1%, 26.8%]` | +0.0152 `[+0.0079, +0.0227]` | 100.0% `[83.2%, 100.0%]` | +0.0797 `[+0.0580, +0.1068]` | +0.0797 `[+0.0557, +0.1038]` | 20.0% | 2.24 | 2.67 |
| `try_everything` | 99 | 24 | 24.2% `[16.2%, 32.3%]` | +0.0217 `[+0.0140, +0.0304]` | 95.8% `[79.8%, 99.3%]` | +0.0857 `[+0.0668, +0.1021]` | +0.0857 `[+0.0672, +0.1034]` | 20.0% | 2.24 | 2.65 |

### Clean False-Alarm Rate by Model Specification (`n=30` G1 clean scenarios)
| Stratum | N | Subgroup FP [Wilson 95% CI] | Noise FP [Wilson 95% CI] | Shift FP [Wilson 95% CI] |
| --- | --- | --- | --- | --- |
| `clean, well-specified` | 24 | `1/24 (4.2%)` `[0.7%, 20.2%]` | `1/24 (4.2%)` `[0.7%, 20.2%]` | `0/24 (0.0%)` `[0.0%, 13.8%]` |
| `clean, misspecified` (`logreg` on subpop) | 6 | `4/6 (66.7%)` `[30.0%, 90.3%]` | `4/6 (66.7%)` `[30.0%, 90.3%]` | `0/6 (0.0%)` `[0.0%, 39.0%]` |

### Paired Differences
| Comparison | N | Diff Final Gain [95% CI] | Diff Accept Rate [95% CI] | Diff TEST Gain [95% CI] | Verdict |
| --- | --- | --- | --- | --- | --- |
| `smart_vs_fixed_playbook` | 99 | -0.0059 `[-0.0106, -0.0015]` | -0.0505 `[-0.1212, +0.0255]` | -0.0033 `[-0.0093, +0.0027]` | **loss** |
| `smart_vs_random` | 99 | +0.0068 `[+0.0005, +0.0131]` | +0.0606 `[-0.0053, +0.1313]` | +0.0085 `[+0.0015, +0.0165]` | **win** |
| `smart@0.01_vs_fixed_playbook` | 99 | -0.0069 `[-0.0118, -0.0021]` | -0.0707 `[-0.1414, +0.0000]` | -0.0033 `[-0.0093, +0.0027]` | **loss** |
| `smart@0.01_vs_random` | 99 | +0.0059 `[-0.0002, +0.0123]` | +0.0404 `[-0.0303, +0.1010]` | +0.0085 `[+0.0015, +0.0165]` | **tie** |


## (d) Offline Chooser LODO & LOFO Generalization
- Measured on the `150`-scenario `20,000`-row medium offline grid (`50/15/20/15` split): `linucb` beat `fixed_playbook` on `random` (`+0.0016` vs `+0.0000`), `LODO` (`+0.0009` vs `+0.0006`), and `LOFO` (`+0.0014` vs `+0.0006`), while trailing `try_everything` (`+0.0018`) on `LODO`/`LOFO` due to `0.760` needless-repair rate on clean/unmaterialized scenarios.


## (e) Scaling Curves
_Scaling curves skipped: no scaling results Parquet found yet (`data/benchmarks/scaling_results.parquet`). Run `scripts/run_scaling.py` to populate._


## Where It Did Not Work (Honest Limitations)
1. **Learned chooser vs fixed playbook:** On the `99`-scenario G1 end-to-end benchmark, `smart` beat `random` (`+0.0068`, CI `[+0.0005, +0.0131]`), but **lost to `fixed_playbook`** (`-0.0059`, CI `[-0.0106, -0.0015]`), which encodes our own measured empirical findings.
2. **Noise detector confuses model misspecification with label noise:** On `clean, misspecified` runs (`logreg` on `synth_binary_subpop`/`synth_multiclass_subpop`), `noise_detector` fired on `4/6` (`66.7%`, Wilson `[30.0%, 90.3%]`) at `10.1%–18.7%` estimated noise with `0.72–0.75` group concentration, vs `1/24` (`4.2%`, `[0.7%, 20.2%]`) on `clean, well-specified` runs.
3. **Subgroup scenarios rarely materialize for boosted models:** `hist_gbm` (`1/12 = 8.3%`), `lightgbm` (`1/12 = 8.3%`), `xgboost` (`2/12 = 16.7%`), and `random_forest` (`3/12 = 25.0%`) rarely materialized subgroup drops vs `logreg` (`6/7 = 85.7%`).
4. **Quota shortfalls (`6` per `family x model`):** `noise` (`logreg` `5/6`, `random_forest` `5/6`), `subgroup` (`random_forest` `3/6`, `xgboost` `2/6`, `hist_gbm` `1/6`, `lightgbm` `1/6`), and `shift` (`logreg` `5/6`, `hist_gbm` `5/6`) fell below quota within `12` tries.
5. **Out-of-support feature shift:** `mean_scale` shifts outside training support cannot be repaired by importance reweighting or thresholds without labeled recent data.
6. **S1-type model misspecification:** Linear `logreg` cannot fit opposite slopes across two subgroups simultaneously without >2% majority-group harm, and ModelMedic has no model-family-switch repair yet.
7. **Small holdout size power:** At `10%` holdout, Verifier true accept rate was `6.7%–10.0%` (improving to `20.0%–33.3%` at `20%` holdout).

## Charts
- Generated `3` chart(s): `detector_power_fp.png`, `verifier_calibration.png`, `g1_e2e_outcomes.png`
