# Modelling appendix · fixed screening experiments

The decision metric is mean absolute dollar error per shipment. The scorer's private metric remains unknown. This screen uses all training prices within each fold. It excludes quote_signal and stops on 31 August 2025. No hyperparameters or blend weights were optimised.

## Reproduce from the project root

Use the project Python 3.12 environment. The modelling pins include the EDA lock and leave the supplied scorer environment specification intact. The dependencies were imported and tested locally. Keep the existing eda/diagnostics modules and archived target_G3_linear.csv and target_G3_tree.csv tables for benchmark checks.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r modelling/requirements.txt
python -m pip check
python -m modelling.data
python -m modelling.verify --features
python -m modelling.train A B native robust C mix catcheck
python -m modelling.evaluate final
python -m modelling.verify
python -m modelling.importance
python -m modelling.visualise
```

The last three steps assume the saved spatial runs in outputs/modelling/runs for full verification and figure 75. The evaluation command only reads completed fits. Stage D is excluded from these commands because automatic review stopped both spatial training attempts over a potential external Visual Studio telemetry disclosure. Do not rerun the interrupted jobs without resolving this. The coverage ledger records every planned block. Generated results are local and ignored by Git. For a fresh checkout without spatial files, use `python -m modelling.evaluate A B native robust C mix catcheck` for the chronological ledger and tables.

## Experimental design

data.py reuses expanding splits with 9,255, 19,110 and 28,806 training rows. The next two months supply 9,855, 9,696 and 9,671 observations respectively. Predictions remain frozen throughout each two-month horizon. Features and preprocessing live in features.py and history.py. models.py handles target scaling and dollar reconstruction, boosters.py handles library adapters, config.py defines the fixed experiments and train.py writes predictions and timings. Seeds are fixed. Model timings exclude feature construction, and concurrent jobs compete for CPU.

A compares seven families on squared RPM. B and robust vary target and loss. Native compares categorical representations. C, mix and catcheck compare feature additions and selected controls. D tests four alternatives in space. Each of 49 named specifications has M0, M1 and M2 outputs. Several predictions coincide by design, since M0 ignores F5. M2 is the arithmetic mean of reconstructed prices. It needs the index model. Missing individual indices use the training median and an indicator.

| Family | Fixed comparison and motivation | M1 MAE | Median fit / prediction seconds |
|---|---|---:|---:|
| CatBoost | 160 depth-six symmetric trees for interactions | 113.53 | 2.449 / .010 |
| Additive ridge | Low-cost linear reference with mileage hinges | 115.47 | .022 / .005 |
| NumPy | Archived 64-round booster for continuity | 116.15 | 2.171 combined |
| Histogram boosting | sklearn, 120 rounds and 15 leaves | 126.83 | 2.250 / .106 |
| XGBoost | Depth-five histogram trees, 120 rounds | 127.75 | 1.093 / .036 |
| LightGBM | Leaf-wise growth, 15 leaves and 120 rounds | 128.00 | .426 / .067 |
| Extra Trees | 64 randomised trees, minimum leaf 10, 70% features | 131.72 | 11.737 / .100 |

Standard boosters use learning rate 0.08. Equal objectives do not imply equal capacity or compute. Training-only indicator columns encode unknown levels as all zeros. Native tests use a reserved string for CatBoost and missing codes for other libraries. CatBoost uses one_hot_max_size 128 for all tested categorical cardinalities to avoid target statistics within dates. This tests the native interface under a constraint. Unrestricted ordered target encodings were excluded. Native M1 MAE was 114.00 for CatBoost, 143.74 for LightGBM, 145.49 for histogram boosting and 158.98 for XGBoost. CatBoost native M0 improved by only $0.18.

The additive fit minimises summed Huber loss plus half the squared non-intercept coefficients. Its quadratic region extends to absolute residual 0.10 on the training scale. RPM uses dollars per mile, log RPM is multiplied by training median RPM, and direct price is divided by median miles. The local log approximation makes the threshold comparable near the median. Inverse log predictions use exponentiation without a mean correction. CatBoost uses Huber delta 0.10 and LightGBM uses huber alpha 0.10 with median-centred scaled targets. Their tree updates differ. XGBoost pseudo-Huber is smooth and was excluded from the exact Huber comparisons. CatBoost MAE loss improved M1 to $111.73 but worsened worst-month MAE from $143.99 to $147.49.

## Reading feature suffixes

- basic is F0 with equipment, endpoint indicators, distance basis and W3 absolute weight, sign and missing indicators, fold-median imputation. Raw weights remain intact. weekday adds day of week (G1).
- 1 adds G3 supplied coordinates, great-circle geometry, distance ratio and excess, directional differences, bearing, eight training-derived clusters and log route frequency. All counts without prices use only the training partition.
- 2 adds weekend, day, fractional position, week of month, month end and weekly and within-month cycles. No annual extrapolation or holiday coefficients with only eight months and few comparable events. Relative to weekday plus G3, M0/M1 log Huber worsened from 150.93/102.13 to 154.65/105.90. CatBoost worsened from 141.26/113.53 to 142.55/115.19.
- 3 adds equipment slopes for log distance and weight, distance by weight, inverse miles, reverse-route and route-equipment counts and directional indicators for routes with at least 40 training loads.
- 4 adds earlier pickup, delivery, equipment, route and route-equipment RPM medians, log counts and route spread. For count n use (n × median + 5 × parent)/(n + 5). The first three shrink to global history, route to the two endpoint estimates averaged, and route-equipment to route plus equipment minus global. Route standard deviation shrinks to global spread. Empty history starts at zero with a cold indicator. Emit a whole day before updating. Never rescale these features with future prices. Freeze at each cutoff. M1 additive MAE rose to 104.58 and CatBoost M0/M1 reached 158.65/147.94. F4 can encode obsolete price levels.
- 5 adds centred market by log distance and equipment to M1. The main index and missing flag already enter every M1. F1+3 gave 101.95, F1+5 gave 101.72 and F1+3+5 gave 101.55. This small increment supports keeping a simpler comparator.

## Decision evidence

1. Indexed additive log RPM Huber, 135. The 191 coefficients took a median 0.440 seconds to fit and 0.005 seconds per forecast batch. WAPE 4.23%, R² 0.841. MAE rose from 95.57 to 107.74 with horizon and reached 147.57 on missing index rows. Below 1, M0/M1/M2 scored 90.23/101.83/85.97 versus 150.76/101.55/118.02 overall. The low subset is August-heavy. No threshold rule follows.
2. CatBoost squared RPM, 1. Test modest depth and regularisation choices later. It trades pooled accuracy for stronger August results and different residuals. Ordinary error correlation with the first fit is 0.888 versus 0.998 for its RPM Huber twin. Check paired errors before considering a cross-family ensemble.
3. No-index additive log RPM Huber, 14. First test sensitivity to stale history and unseen locations. Against NumPy the MAE difference is −0.22 [−14.95, +15.27]. Below 1 it scores 161.79 versus 104.27 for CatBoost M0. Keep NumPy as the restricted reference.

Intervals resample 3,000 circular sequences of seven-day blocks across March–August using the same dates for both fits. Sum daily loss differences and divide by sampled shipment counts. Percentile bounds condition on fitted predictions, omit training uncertainty and do not adjust for selection. Errors are prediction minus price. The extreme flag below $1 or above $5 RPM is retrospective only. Within-fold permutation of encoded blocks five times raised leader MAE by $261.16 for mileage, $96.04 for equipment, $63.83 for geography, $29.82 for weight and $24.48 for market. Reconstruction mileage stays fixed. Correlations and broken interactions can dilute or inflate effects. These are model sensitivities, not causal estimates.

## Transfer coverage and December analogues

For seed 2025 and 16-city blocks, 4/4, 4/4 and 1/4 blocks completed. For seeds 2026 and 2027 only the first fold completed (4/4 each). Eight-city blocks reached 2/8 in the first fold only. No 32-city block completed. City-count sensitivity remains unresolved. Earlier full G3 reference tests on report page 24 concern different fits. The March–June comparison covers 19,551 shipments with 14,956 each in pickup-only and delivery-only tests and 4,595 with both unseen. A cross-block load appears twice in separate roles. Never sum roles as independent observations. The route test removed one fifth of training routes and evaluated 5,490 later loads across three folds. Spatial tests assume supplied coordinates even without an index.

Chronological M0 reconstructed coordinates from training cities using only the six December fields. Every lookup agreed with supplied coordinates. This cannot recover a completely new location. The exploratory Dry Van checks below use the original archived G3 forecasts. A four-load difference arises from sign correction. No December prediction was made.

| Slice | Loads | RPM Huber | Log RPM Huber | NumPy squared RPM |
|---|---:|---:|---:|---:|
| Lexington to Fort Wayne | 11 | 35.86 | 39.23 | 28.65 |
| 300–420 miles | 1,246 | 45.37 | 48.44 | 43.67 |
| Also 27–37k lb, raw | 554 | 41.80 | 45.13 | 38.43 |
| Also 27–37k lb, absolute | 558 | 41.77 | 45.11 | 38.37 |

## Evidence files and official references

Under outputs/modelling, summary.csv ranks configurations by available metrics, scores.csv contains subgroup results, oof.csv contains the paired forecasts and fits.csv records timings and size. See bootstrap.csv, corr_*.csv, importance*.csv, december_check.csv, spatial_coverage.csv, spatial.csv and spatial_predictions.csv for diagnostics. Only complete design-fold combinations enter spatial.csv. The charts folder holds 14 presentation PNGs and model_development_charts.pdf combines them.

[CatBoost categorical processing](https://catboost.ai/docs/en/features/categorical-features) · [CatBoost regression losses](https://catboost.ai/docs/en/concepts/loss-functions-regression) · [LightGBM parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html) · [XGBoost objectives](https://xgboost.readthedocs.io/en/stable/parameter.html) · [Histogram boosting](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) · [Extra Trees](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html)
