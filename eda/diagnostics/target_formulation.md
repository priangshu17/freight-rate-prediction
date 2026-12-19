# Target formulation and market sensitivity

Report pages 21–24 contain the main findings. This appendix documents the experiment contract, numerical checks and full result files. Run after the [previous diagnostics](combined_price_market.md) in the existing Python 3.12 environment. No dependency changes. The Windows process pool uses five workers. Fit scripts cap numerical library threads per worker.

## Reproduction

From the project root, with the original calendar, development_predictions.csv and probe_predictions.csv present under outputs/eda/diagnostics/tables, run in order.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$python = '.\.venv\Scripts\python.exe'
& $python eda/diagnostics/target_stats.py
& $python eda/diagnostics/targets.py grid
& $python eda/diagnostics/target_identity.py
& $python eda/diagnostics/targets.py complete
& $python eda/diagnostics/targets.py transfer
& $python eda/diagnostics/score_targets.py
& $python eda/diagnostics/test_targets.py
& $python eda/diagnostics/plot_targets.py
```

The grid covers G1. The complete command repeats seven comparisons with G3. Transfer covers three selected configurations across both geographical designs. Each invocation writes only this phase's ledgers. Run all steps after changing data or definitions. The report contains reviewed numbers and needs manual reconciliation after changes. Print report/technical_report.html to A4 at 100%, no margins or browser headers, background graphics enabled.

## Reading the evidence

All paths below are relative to outputs/eda/diagnostics. The target_runs directory stores unrounded intermediate forecasts and solver logs per fold. The tables directory contains these files.

| File | Interpretation |
|---|---|
| target_influence.csv | Omit 0 is the full saved sample. Other numbers are months removed from the score, without refitting. Delta is M1 minus M0 MAE. |
| target_stats.csv | Four distinct responses, full and ordinary-only summaries, within month, equipment, distance, index band and tail. Kurtosis is excess. MAD is unscaled. Blank correlations mean insufficient variation or missing index. |
| target_variance.csv | Ratio of largest to smallest within-mileage variance. Brown–Forsythe uses deviations from group medians. Numerically zero p-values indicate underflow. |
| target_summary.csv | Start here for pooled results, worst month, monthly population SD, bias and subset MAEs. |
| target_scores.csv | Dollar metrics by fold, month, equipment, miles, tail, extreme status, index band and directional route novelty. Negative counts show uncorrected estimates below zero. |
| target_G1_linear.csv, target_G1_tree.csv, target_G3_linear.csv, target_G3_tree.csv | Chronologically paired prices, IDs and labels for development only. |
| target_transfer.csv | Independent model fits under masked routes and 8-, 16- and 32-city blocks. Filter on size, seed, geo, role, fold and market. Size 0 indicates artificially withheld routes. |
| target_bootstrap.csv | Change in MAE against W3 G1 linear T2 Huber M1 on identical rows. Negative favours the candidate. |
| target_identities.csv | Matched dollar fits versus weighted RPM, raw log-price versus log-RPM prediction discrepancies, solver gaps. |
| target_fits.csv | Per-fit counts, response scale, Huber transition, solver gap, elapsed fit seconds and smearing diagnostics. factor0/1/2 and logvar0/1/2 use ≤500, 500–1,500 and >1,500 miles. |
| target_formulation_charts.pdf | Fourteen slides, with standalone 3,840 × 2,160 PNGs in charts numbered 52–65. |

### Scope and chronology

Only January–August 2025 enters analysis. The three original expanding windows are unchanged. All evaluation sets are disjoint and total 29,222. W3 uses magnitude, original sign and unavailable flags, plus a training median. No labels enter prediction features. G1 uses the original design and G3 appends the previous training-derived geography. No quote or final validation file is used. No September–October fitting, descriptive results or scoring enter this phase.

M0 omits the market index including its indicator. M1 adds the median-filled index and missing flag. M2 averages matched original-dollar predictions. The value 1 is used only in reporting. Among observed low-index loads, August accounts for 2,658 / 4,096. Omitting August moves the M1 minus M0 gap from +$11.94 to −$17.94. Omitting March moves it to +$25.94. May and June have no low-index rows. On all loads, the index advantage stays between $37.66 and $63.11 after omitting any one month. A month omitted from scoring may still have contributed training observations at a later origin.

### Transformation and units

All prices and miles are positive. For each observed price y and distance d define r = y/d. Alongside total price T1 and RPM T2, T5 = ln y and T6 = ln r. T3 and T4 reuse r. Back-transform by identity for T1, multiplication by d for T2–T4, exponentiation for T5 and d times exponentiation for T6. No clipping, deletion or correction of evaluation prices occurs. The same six ordinary mileage bins apply throughout.

Median RPM was 2.045 for Dry Van, 2.213 for Flatbed and 2.310 for Reefer. Monthly medians ranged from 2.029 in January to 2.248 in June. The rank correlation with market index was 0.250 for RPM and 0.042 for price. Logs preserve these ranks. Removing the extremes descriptively reduces excess kurtosis from 116.18 to 3.68 for RPM and from 29.53 to 0.87 for log RPM. Neither symmetry nor normality is a selection criterion. A variance test on unmodelled target bands combines real differences in shipment mix and heteroscedasticity. Log-residual variance by mileage in the inner forecasts supplies the separate conditional check. The tests assume independent rows and are exploratory with repeated routes or dates.

### Comparing objectives

For r̂ = f(x), ŷ = d f(x), so y − ŷ = d(r − r̂). Taking absolute values gives d |r − r̂| and squaring gives d² (r − r̂)². Summing each identity and dividing by n proves the original-price MAE and MSE equivalences. T3 uses d / mean(d) in absolute loss. T4 uses d² / mean(d²) in squared loss. The normalisation drops a positive constant from the data term, preserving its minimiser without regularisation. With a fixed penalty it changes the penalty's relative strength. Concentrating weights on long trips also changes tree partition choices.

The additive design uses the earlier weekday, city, equipment, log miles, hinge and W3 predictors. For scale s, regress y_target / s, then multiply by s before inversion. Use s = median training distance for price, 1 for RPM and 1 / median training RPM for both log targets. The log scale uses the derivative of ln r at typical r. A common 0.10 Huber transition in normalised units maps to about $95.46–$95.78 or 0.0468–0.0489 log units in these folds. All additive losses use half the sum of squared normalised slopes as penalty, excluding the first column. Squared loss uses half squared residuals. For absolute loss, scaling the response back multiplies the effective native-scale slope penalty by 1/s relative to raw L1 units. For squared and correspondingly rescaled Huber losses the factor cancels. This defines a common convention, not universal optimal regularisation.

DX explicitly fits the direct-price design diag(d)X, including the distance-only first column. It matches the representable functions of RPM regression. Scaling that design and response by mean(d) for L1 or root mean square miles for L2 reproduces the normalised weighted penalties. For the absolute solver the dual vector must be orthogonal to the unpenalised column, which here is proportional to distance. The corrected feasibility check tests this condition. All reported absolute fits met relative primal–dual gap < 0.00001. Huber with a constant dollar transition behaves differently from Huber with a constant RPM transition. The unadjusted direct G1 price models sometimes predict negative prices. This is a limitation of the unrestricted additive form.

For z = (log₂(d/500) − μ)/σ, ln d = ln 500 + (ln 2)μ + (ln 2)σ z. Thus an intercept and z span the exact offset between the two log responses. An unpenalised linear fit can shift coefficients without changing any residual. A ridge penalty on z changes under the shift. Numerical tolerances can also change predictions. The offset identity is tested in every outer window. Ordinary trees cannot represent this continuous offset exactly with finitely many constant leaves.

### Nonlinear diagnostic and retransformation

The environment could not retrieve LightGBM. target_tree.py implements fixed gradient boosting using NumPy. Each of 64 rounds fits a depth-three regression tree to negative gradients with at least 30 observations per leaf. Candidate splits use up to 64 bins determined entirely from training values. The solver maximises weighted between-child improvement and updates each terminal value by the squared-loss mean, absolute-loss weighted median or Huber score root. Shrinkage is 0.10. A direct exhaustive split test checks each level against histogram search on synthetic weighted examples. These are small fixed diagnostics, not claims about the best possible tree ensemble. Median G1 M1 fit times across the three windows were about 0.31 s for additive RPM Huber, 0.33 s for additive log RPM Huber and 1.04 s for tree squared RPM. Timings exclude preprocessing and vary with concurrent load.

For squared log fits alone, predict the final training month from strictly earlier data (January predicts February, January–March predicts April, January–May predicts June). Fit transformations again inside each inner split. Duan's factor is the arithmetic mean of exp(log observed − log predicted), equal to mean observed / predicted computed as a mean of individual ratios. Apply that one factor to predictions from the complete outer training window. This independent calibration slice avoids in-sample residual shrinkage, but uses a smaller history and can incorporate calendar drift. Conditional means require a conditional expectation of the exponentiated residual. A global factor can fail when that expectation varies with x. A factor below one can reflect systematic calibration error. It is not a lognormal variance correction. Huber estimates a robust location, not generally a mean or a median.

### Shortlist, uncertainty and checks

The G1 chronological screen retained additive T2 Huber, additive T6 Huber and tree squared T2. G3 also repeats weighted T3/T4, T5 Huber, T6 absolute and the shortlisted objectives for both families. The separate spatial suite refits all three shortlisted combinations for both G1 and G3 under the masked route test and the five earlier city designs. New-route scores in the time folds use actual training membership. Do not combine overlapping holdout scenarios. Under G3 + M1 the log-RPM advantage in all 15 pooled city comparisons is small. With M0 in the original 16-city blocks, tree squared RPM reached $143.44 for new pickups versus $149.30 for additive RPM Huber. With M1 those figures were $121.30 versus $102.76. The index decision remains open.

The paired bootstrap resamples circular seven-day blocks 3,000 times with seed 2025. It preserves day clusters and weights each sample by the number of included loads. It conditions on fixed forecasts, can cross window boundaries and is exploratory across many comparisons. On G1 M1 the T6 Huber difference was −$0.41 [−$1.26, +$0.44] overall and −$3.59 [−$4.74, −$1.70] below 1. The latter subset remains heavily concentrated in August. On new routes between known cities T6 lost to T2 ($95.74 versus $94.28). Keep both robust formulations. Weighted objectives remain useful mathematical controls. No operational model, threshold or market policy is selected.

WAPE is 100 times total absolute error divided by total observed price. R² uses the score subset's mean price as its reference. Bias uses predicted minus observed. Verification checks the old benchmark, holdout membership and chronology, the three paired market scenarios, log inversion, smearing cutoffs and all seven pooled metrics.

### Sources

- [Rana and Caplice, MIT Center for Transportation and Logistics](https://ctl.mit.edu/forecasting-long-haul-truckload-spot-market-rates) for freight forecasting context.
- [Forecasting: Principles and Practice, transformations](https://otexts.com/fpp3/decomposition.html) and [accuracy and bias adjustment](https://otexts.com/fpp3/toolbox.html).
- [Duan (1983), Smearing Estimate: A Nonparametric Retransformation Method, JASA 78(383), 605–610](https://doi.org/10.1080/01621459.1983.10478017).
- [Friedman (2001), Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451).
- [Scikit-learn regression metric definitions](https://scikit-learn.org/stable/modules/model_evaluation.html).
