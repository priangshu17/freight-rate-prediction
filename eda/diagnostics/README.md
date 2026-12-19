# Chronological validation and signal diagnostics

This checkpoint covers the split infrastructure, quote stability and A1-A4 feature comparisons using only the labelled CSV. Subsequent investigations and reproduction commands cover [weight quality and geographical generalisation](weight_geography.md), [combined preprocessing, price tails and market reliability](combined_price_market.md) and [formal target comparisons](target_formulation.md).

## Reproduce from the repository root

Use the existing environment and the same requirements as the EDA. No additional dependencies or network access are needed. Run the original EDA first if its tables are missing. The model and statistics are deterministic, with no sampling or random initialisation.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe eda/diagnostics/backtest.py
.\.venv\Scripts\python.exe eda/diagnostics/stability.py
.\.venv\Scripts\python.exe eda/diagnostics/verify.py
.\.venv\Scripts\python.exe eda/diagnostics/plots.py
```

Open [the editable report](../../report/technical_report.html) with the figures folder beside it. To export the reviewed draft, print to PDF in Edge, A4, 100% scale, zero margins, backgrounds on and browser headers and footers off. The prose and tables contain reviewed values. If the data or implementation changes, reconcile those values before exporting.

## Model specification and scope

For miles d and total dollars y, train an additive model of r = y/d and return d times its predicted unit rate. This is a fixed diagnostic choice, not the outcome of a target search. The four variants share the training rows, evaluation IDs, model, target, penalty, preprocessing and cutoff. A1 uses pickup, delivery, equipment, weight, distance and date. A2 adds the market value and its unavailable indicator together, A3 adds the quote and A4 adds both signal sets. The market contribution therefore includes any benefit of its missingness flag.

- Use indicators for pickup, delivery, equipment and weekday. Learn their vocabularies from earlier months. Unseen levels give zeros within their field. No ID numbers, month rules or target averages are features.
- Use log2(d/500) and five positive-part terms max(0, log2(d/500) − k), k = −2, −1, 0, 1, 2. The doubling grid allows more flexibility at short distances. The preliminary implementation used bands. This version uses continuous segments to avoid jumps at band edges.
- Map nonpositive or absent weights to unavailable for this baseline only. Add a flag and fill with the training median. Market uses the same fold-specific median and indicator approach for missing values. Standardise numeric features using the filled training mean and population SD. Leave indicator columns unscaled. The observed quote column is complete.
- Minimise the **sum** of Huber losses plus 0.5 times the sum of squared non-intercept coefficients. The fixed 0.10 dollar-per-mile transition is a round diagnostic tolerance, not a tuned optimum. The small ridge term stabilises redundant indicator columns. The iteratively reweighted least squares update uses w = min(1, 0.10 / |error|), with unit weight at zero. Stop at a maximum coefficient change below 1e-7, fail after 100 iterations. All 12 fits converged. No price clipping or label exclusions.
- Each pair of future months is scored using one frozen model and the corresponding shipment inputs. This tests predictions conditional on those fields being observable at pricing time. It does not forecast the future index or prove that it was available at the cutoff. Training expands only when the next pair starts. The 9,523 September–October rows are counted and described, never modelled.
- Compute MAE = mean(|e|), RMSE = sqrt(mean(e²)), MedAE = median(|e|) and WAPE = 100 × sum(|e|)/sum(|y|) using total-dollar errors. Positive relative gain means lower error than A1. Pooled scores weight trips equally. Monthly variability is the population SD of six monthly MAEs. WAPE and MAE have the same ranking on identical positive-price rows. A large RMSE can coexist with small typical errors. None of these metrics is claimed as Spotter’s private score.

## Output index

All analytical files are under [outputs/eda/diagnostics](../../outputs/eda/diagnostics/). The tables directory contains the following.

- **calendar.csv, fit_audit.csv** record folds, training medians, convergence and signal slopes in original units. The final row of calendar.csv describes the reserved plan, not an executed fit.
- **development_predictions.csv** is a local ledger with observed prices and four estimates for each March–August trip. Keep it out of the submission. It contains labels. **metrics.csv** holds the 40 period-by-variant results. **ablation.csv** adds worst months and variation.
- **quote_periods.csv** includes all observations, January–August, March–August and individual months. The percentages within 1%, 5% and 10% compare |r−q|/r to each tolerance including the boundary. The separate within_005_pct field uses an absolute gap of 0.05. The two gaps measure median absolute deviations from the proposed relationships, whereas sum_mad is centred on the monthly median of r+q. The monthly median sum minimises absolute deviation from a constant. This supports 4.15 in the four inverse months only. No relationship enters fitting or prediction.
- **quote_distributions.csv** includes mean, sample SD, range and quantiles of price, quote, RPM, difference, sum and centred inverse residual. **quote_weekly.csv** includes partial edge weeks. The plot shows only complete Monday–Sunday weeks. **quote_rolling_28d.csv** has 277 overlapping trailing windows. All correlations use individual loads, with average ranks for ties, without averaging daily correlations.
- **quote_subgroups.csv, subgroup_summary.csv** cover monthly equipment, 500-mile band, origin and destination comparisons. The display requires 30 observations per group to reduce small-sample noise. Absolute rank correlations of at least 0.8 and below 0.3 describe strong and weak associations. These are reporting thresholds, not hypothesis tests. The subgroup families overlap.
- **comparison_to_brief.csv** compares local results against the supplied preliminary numbers for audit only. Overall MAE differences for A1 through A4 were +$2.51, +$0.17, +$3.43 and +$2.63. All ten rank correlations matched at three decimals and the ranking of pooled MAEs was unchanged. Market-only MAE improved by 32.07%, versus about 31% previously. The exact previous code, penalties and fitting details are unavailable, so no single implementation difference can be identified as the cause.
- **signal_charts.pdf** and **charts/** contain figures 23–30, continuing the EDA series. Individual PNGs are 3,840 × 2,160 at 300 DPI. Figures 23 and 29 are the shortest way to show the failure mechanism and its dollar cost. The main report has its own figure numbering.

## Decision log

- Use forward two-month windows. A random split would mix dates and allow the same quote behaviour on both sides. A one-month refit would allow earlier updates than the requested horizon.
- Provisionally leave the quote out of the primary model. It lowered March MAE but reversed in April. Its provenance is unknown. A4 beats A1 overall but loses to A2. The incremental quote comparison is A4 versus A2.
- Keep market as a candidate subject to timestamp, definition and shift checks. It won five months yet narrowly lost the latest two-month window. A1 measures performance with the six December-compatible inputs. No missing signal is replaced with an assumed future value. A1's general score cannot establish the December route's accuracy.
- The recorded three folds are development evidence, not a final benchmark. Neither feature has proven leakage status. Do not score the reserved window until modelling decisions are frozen.

## Method sources

The report links the [rolling-origin evaluation chapter](https://otexts.com/fpp3/tscv.html), [forecast evaluation review](https://link.springer.com/article/10.1007/s10618-022-00894-5), [preprocessing guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) and [Huber loss definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.huber.html). The supplied [tsdataleaks abstract](https://arxiv.org/abs/2402.10522) discusses possible competition leakage but does not establish provenance here. The supplied Kaggle discussion returned no readable body and was not used. References for later investigations remain outside this checkpoint.
