# Combined preprocessing, price tails and market reliability

## Reproduction from the project root

Use the existing Python 3.12 environment and eda/requirements.txt. First reproduce the [signal](README.md) and [weight and geography](weight_geography.md) ledgers if absent. Run these scripts in order. No new packages are needed.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe eda/diagnostics/factorial.py
.\.venv\Scripts\python.exe eda/diagnostics/probes.py
.\.venv\Scripts\python.exe eda/diagnostics/tails.py
.\.venv\Scripts\python.exe eda/diagnostics/market.py
.\.venv\Scripts\python.exe eda/diagnostics/check_probes.py
.\.venv\Scripts\python.exe eda/diagnostics/plot_probes.py
```

Results go to outputs/eda/diagnostics/tables, with figures 39–51 under charts and combined_price_market_charts.pdf alongside them. Report pages 13–20 are reviewed HTML with generated figure assets. Reconcile tables and text after any data change, then print to A4 with margins off, background graphics on and browser headers and footers off. The local prediction ledgers contain development data and are unsuitable for submission.

## Boundaries

Only January–August 2025 is used in this checkpoint. Training sizes 9,255 / 19,110 / 28,806 precede the disjoint March–April, May–June and July–August evaluation windows of 9,855 / 9,696 / 9,671 loads. The original calendar has a reserved row which is never scored. The original quote feature is discarded. Model scripts never read validation. The distribution and chart scripts read only the later dates and index. The December file is used for a header check. No charts or statistics of validation inputs enter fitting, selection of thresholds, loss functions, hyperparameters or blending weights.

## Factorial design

M0 omits market_index and M1 includes the index with a median fill and missing indicator. W1 treats negative weights as unavailable. W3 preserves magnitude and adds a sign flag alongside the unavailable flag. All medians, categorical columns and scales are learnt on each training subset. G1 keeps the original names and mileage. G3 adds the [previously specified spatial features](weight_geography.md). The original Huber transition, penalty and spatial clustering seed are fixed. Four blocks of 16 withheld cities are repeated with seeds 2025, 2026 and 2027. Eight blocks of 8 and two blocks of 32 use seed 2025. These are overlapping stress tests. Removing cities changes both training size and composition. Neither seed nor block size was chosen by score.

- factor_predictions.csv identifies each fit by fold, size, seed and block. Block time is the unmodified chronology. Block route masks a fifth of observed directional routes. Numeric blocks remove both roles of every withheld city. When endpoints lie in different blocks, a load tests each unseen role separately. Do not sum scenarios.
- factor_scores.csv contains MAE, RMSE, median absolute error, signed bias and WAPE. factor_effects.csv reports the MAE contrast (W3G3 − W1G3) − (W3G1 − W1G1) at fixed market availability. Positive means the weight change helped less under G3.
- The pooled W3 spatial gain with the index spans $7.45–$10.09 for new pickups, $8.46–$10.37 for new deliveries and $10.60–$14.20 for two new cities. A simple geographical switch remains unevaluated and is not recommended from these tests. W3 + G1 isolates the price and market questions below.

## Price and loss diagnostics

The previously defined RPM bands below 1 and above 5 describe evaluation strata only. These cutoffs also define the binary training response of a separate risk probe. The rates themselves never enter its inputs. O4/O5 learn different cutoffs in each training fold. The audit and the probes have separate data paths.

- price_distribution.csv and price_by_*.csv give conditional rates, tail counts, prices, percentiles and IQR. price_tests.csv tests any tail versus ordinary. Chi-square approximations in sparse cells warrant caution. For routes we count unordered pairs of extreme loads sharing a route and randomly reassign the observed tail count 4,999 times using seed 2025. Seven tests use a Bonferroni adjustment.
- peer_audit.csv uses median, raw MAD and quartiles from other observations only, with route_2 denoting directional route plus equipment. equipment_3 adds month and miles to equipment, equipment_2 uses equipment and miles. Each requires four peers and positive MAD. These retrospective comparisons span January–August, including later peers, and are isolated from prediction. peer_ratios.csv, mad_sensitivity.csv and bakersfield.csv document the results. The earlier 0.262 / 1.001 / 3.429 ratios become 0.266 / 1.000 / 3.470 with our window and exact leave-one-out rule. No inference about the reserved months follows.
- multipliers.csv compares A2 errors and ratios by tail. A large dollar gap increasing with expected price alongside a roughly scale-independent ratio is compatible with multiplicative shocks, including operational premiums. Conditioning on unit-rate extremes, mathematical coupling to distance and forecast error can themselves induce this pattern. tail_cutoffs.csv varies thresholds for reporting.
- tail_predictability.csv evaluates a fixed ridge logistic classifier on W3 + G3 with the index, no class weighting and penalty 10 on slopes. The benchmark probability is the training prevalence. The held-out Brier score of 0.012854 is worse than 0.012802 for that benchmark. Ranking failure of this linear probe cannot establish irreducibility.
- probe_fits.csv gives training-only fences and absolute-loss convergence. O1 fits ridge squared loss, O2 solves penalised least absolute deviations by alternating direction updates with a feasible dual bound, O3 keeps Huber, O4 removes training points outside log-RPM outer fences before recomputing preprocessing, O5 clips training RPM at the same fences before Huber, O6 fits ridge on log RPM and exponentiates. The latter is a sensitivity test with no retransformation correction. Distinct scales give different effective regularisation. No formal target comparison is implied.
- probe_predictions.csv and probe_scores.csv hold common evaluation outputs and monthly, fold and pooled accuracy by tail. Versus preliminary squared / Huber / exclusion MAEs of 116.18 / 102.37 / 102.15, this W3 implementation gives 115.16 / 102.52 / 102.41. A2 on W1 gives 55.22 ordinary and 3,703.99 extreme versus 55.03 and 3,704.78 in the earlier brief. The saved local A2 ledger is authoritative for error shares. The original custom fit and exact exclusion rule are unavailable.
- paired_mae.csv compares differences in absolute errors by 3,000 circular seven-day block resamples from the 184-day ledger, using identical indices per comparison. Subsets are reweighted by counts on sampled days. Conditional on these fits, short blocks preserve local clustering but can cross fold boundaries. They cannot simulate a new season. Intervals are exploratory and unadjusted for multiple model comparisons.

## Index reliability

- market_distribution.csv, market_daily.csv, market_shift.csv and psi_*.csv separate non-missing values and observation coverage. The population stability index sums (p − q) log(p/q) using historical deciles extended to infinity, adding 0.5 to each count before normalisation. Signed standardisation uses later minus earlier divided by the root mean of the two sample variances. KS is a distance, without an independent-load p-value. The previous full-file mean includes September–October and is deliberately not recomputed.
- market_bias.csv covers A1/A2 and W3 controls. Signs are prediction minus actual. The below-1 split, fixed ranges and evaluation deciles are retrospective reporting groups. calendar_adjustment.csv uses actual minus market-independent predicted RPM to describe unexplained price variation. common_support.csv fixes the F3 estimator and compares 0.025 bands with 30 or more loads per month. The ten bands all show more negative August medians, but the same days occur in multiple bands. Treating bands as independent tests would exaggerate certainty.
- market_relations.csv, market_rolling.csv, index_by_*.csv and market_lags.csv describe rank and linear relationships. Within variance shares subtract group means from the index before dividing residual variance by total variance. Positive lag k pairs the current daily mean index with daily median RPM k days earlier. Trailing statistics use the median of previous daily medians, excluding today. Negative lags are leakage diagnostics only. First and seven-day differences and month centering test sensitivity to shared trends. They do not establish publication time.
- market_missing.csv and missing_tests.csv include Mann–Whitney comparisons for RPM, total price and market-independent signed unit errors, and categorical chi-square checks. The historical missing group is small. Missing at random is unproven.
- Market variants keep W3, G1 and Huber. Spline adds positive-part hinges at training quartiles. Shrink scales the standardised index by 1/sqrt(n), multiplying the effective ridge penalty by n. Blend is the fixed arithmetic mean of independent and indexed predictions. Weekday adds separate slope adjustments relative to Monday. Trend uses elapsed days divided by 60, alone with the index or with their product. no_flag retains median imputation. No threshold rule or adaptive weight was fitted.
- restricted_lane.csv lists the 11 historical Dry Van analogues on the December route. The independent model sees only the six supplied non-target columns. No market value is invented. The 11 analogues differ in weight and distance and provide weak evidence for the December curve.

## Decision record and sources

Retain W3 and the supplied geography. Keep both G1 and G3 for subsequent testing. Retain every training price and use Huber as the diagnostic reference. Keep the market index unresolved pending provenance and stability evidence. Carry forward the independent and linear benchmarks, with a fixed blend for sensitivity only. A changed input distribution is measurable. The later conditional price response cannot be tested without later labels.

- [NIST outlier detection](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm) informs modified-Z screening. [Robust regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.HuberRegressor.html) provides background. This project uses its own fixed-scale Huber solver.
- [Forecasting principles on regression](https://otexts.com/fpp2/regression.html) and [dynamic regression](https://otexts.com/fpp2/dynamic-regression.html) inform availability and lag checks. [DAT freight data](https://www.dat.com/blog/where-do-dat-freight-rates-come-from) illustrates benchmark provenance only. The assessment index source remains unknown.
