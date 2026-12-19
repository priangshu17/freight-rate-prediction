# Weight quality and geographical generalisation

## Reproduction

Run from the project root with the Python 3.12 environment described in [the EDA guide](../README.md). The EDA requirements include SciPy. The original requirements are unchanged. Run the [A1–A4 backtest](README.md) first if calendar.csv or development_predictions.csv is absent.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe -m pip install -r eda/requirements.txt
.\.venv\Scripts\python.exe eda/diagnostics/audit.py
.\.venv\Scripts\python.exe eda/diagnostics/weight_geo.py
.\.venv\Scripts\python.exe eda/diagnostics/verify_wg.py
.\.venv\Scripts\python.exe eda/diagnostics/plot_wg.py
```

The scripts write to outputs/eda/diagnostics. Charts 31–38 are available as individual PNGs and in weight_geography_charts.pdf. Four report figures are generated in report/figures. Pages 9–12 of [the editable report](../../report/technical_report.html) contain reviewed results. Follow the export instructions in [README.md](README.md) after reconciling any changes.

## Boundaries and independent checks

The descriptive audit covers all labelled loads and compares unlabelled coverage only. September–October were included in descriptive EDA, so they are reserved from modelling rather than completely unseen. Neither the audit summaries nor the validation rows enter fitting. The expanding windows score March–April, May–June and July–August after training from January up to each window. Every experiment keeps the A2 Huber rate-per-mile specification, including market_index provisionally and excluding quote_signal. W1 and G1 reproduce the A2 ledger on the same 29,222 IDs. Geography tests keep W1 fixed. We have not tested a combined W3 and G3 model.

verify_wg.py rebuilds membership, checks dates and labels, perturbs later inputs to check G3 isolation, and recomputes MAE, RMSE, median absolute error, signed bias (prediction minus actual) and WAPE from saved predictions. No final validation predictions were generated.

## Weight evidence and provisional decision

Compare magnitudes of 47,408 positive and 292 negative recorded weights. At 5%, the two-sided [KS test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html) does not reject equal distributions (D = 0.0410, p = 0.6973). Equipment-specific p-values were 0.626 for Dry Van, 0.760 for Flatbed and 0.848 for Reefer. The respective negative counts were only 155, 70 and 67. These tests have limited sensitivity to small differences.

A randomisation check preserves ties by drawing 292 negative positions without replacement among recorded loads 4,999 times (seed 2025, plus-one correction). KS p = 0.7068. For route concentration, count unordered pairs of negatives on the same directional route. There were 14 pairs across 278 affected routes, with a maximum of two negatives per route. The upper-tail p-value was 0.4812. Pearson chi-square tests gave 17.016 on 9 df by month and 6.514 on 2 df by equipment. Raw p-values of 0.0485 and 0.0385 merit monitoring. Neither passes 0.05/3 across the two chi-square tests and the route test. Dependence among loads could change calibration. Random assignment of signs remains unproven.

W1 treats negatives as unavailable. W2 takes magnitudes. W3 adds a negative flag to W2. Each includes an unavailable flag and uses the training median for unavailable inputs. W4 removes both weight and its indicators. W3E uses equipment-specific training medians with the global training median as fallback. Native missing values are unsupported by this linear solver. W3E changes missing-load MAE from $99.18 to $99.24, giving no reason to add complexity here.

The preliminary W1/W2 MAEs of $102.37/$102.34 were close to the reproduced $102.54/$102.52. Negative-only figures were $213.25/$208.06 versus $214.60/$208.65. The exact reason for the small discrepancy is unresolved. Use the paired results from the frozen implementation. W3 minus W1 averaged −$0.018 overall (95% interval −$0.077 to +$0.041) and −$7.22 on negative entries (−$17.22 to +$2.83). The day bootstrap resamples complete calendar days 5,000 times, conditional on fixed fits. It does not capture serial dependence across days or retraining uncertainty.

Propose weight_clean = abs(weight) before imputation, weight_was_negative and weight_was_missing, keeping raw inputs unchanged. Retain W1 as a comparator. This keeps plausible information and records uncertainty. It does not establish the correct weight of an individual shipment. See [Statistics Canada on imputation](https://www150.statcan.gc.ca/n1/edu/power-pouvoir/ch3/imputation/5214784-eng.htm).

## Geometry and transfer

Haversine distance uses radians and R = 3,958.8 miles. Excess is recorded minus straight-line mileage, ratio is recorded divided by straight-line mileage, and relative gap divides absolute excess by recorded mileage. Each label has one pair across both roles and files. In validation 2,977 of 2,982 repeated directional routes varied, with median range 26.9 miles. The median absolute difference between opposite directional medians was 10.9 miles across 1,809 bidirectional pairs (labelled 6.15 across 1,998). The two-sided sign test orders names alphabetically and drops exact ties, giving p = 0.541 in validation and 0.179 in labelled data. This arbitrary orientation checks for an overall imbalance only. It cannot exclude specific directional effects.

The frozen [reference points](../assets/city_reference.csv) use Plotly's 2014 US cities file, first trimmed name match, Nashville-Davidson for Nashville, plus Birmingham AL, Columbia SC and Reno NV as documented in [the source notes](../README.md). Without state or facility IDs, G4 is an approximate sensitivity check. On 10,553 matched validation trips the supplied and public Pearson correlations were 0.999543 and 0.971555, with 0 and 2,017 trips shorter than the respective straight-line distances. Never infer the cause of offsets from these comparisons. [DHS displacement research](https://www.dhsprogram.com/pubs/pdf/SAR7/SAR7.pdf) describes a possible mechanism in other data. [Census Gazetteer](https://www.census.gov/geographies/reference-files/time-series/geo/gazetteer-files.html) and [GNIS](https://www.usgs.gov/faqs/what-geographic-names-information-system-gnis) are potential cross-checks, not inputs. See also [spot-market freight rate research](https://trid.trb.org/View/1242387).

G1 keeps mileage and endpoint names. G2 adds four supplied coordinates. G3 adds Haversine miles, excess, ratio, signed and absolute coordinate differences, sine and cosine of initial bearing, log1p of directional route frequency and two sets of cluster indicators. Eight clusters are a fixed diagnostic choice. K-means++ uses unique training points with longitude scaled by cos(37 degrees), 30 iterations and seed 2025. Unknown routes get zero frequency, unknown endpoint names get zero city indicators and coordinates map to nearest training centres. Training columns define the categorical vocabulary. Scaling, imputation and counts use only the corresponding training subset. G4 adds the four frozen public coordinates to G1.

For each origin, remove both roles of each of four disjoint 16-city blocks drawn once from the first training window (seed 2025). Cross-block shipments appear once as pickup unseen and once as delivery unseen under different fits. Within-block shipments appear once as both unseen. Separately remove a random fifth of distinct training routes rounded down, keeping endpoints known. Reverse routes can remain. Never sum scenarios or interpret differences between populations as model effects. Removing cities also shrinks the training set. One partition cannot establish robustness to all possible city mixes.

G3 improved all three city scenarios in every window, but helped only 41/64 pickup and 43/64 delivery cities when pooled. The tests support retaining G3 as a candidate for new cities. They do not establish that every term is needed, or that switching models by city status would improve combined performance. Keep G1 as the chronological reference. Validation has 10,539 known routes by shipment, 14 new routes between known cities and 1,447 shipments with one new endpoint. These are coverage counts only.

For the December chart, if coordinates are required, derive the lookup from the training partition at fit time. Lexington maps to (36.99152, −84.99876) and Fort Wayne to (41.31561, −85.36206) in the labelled file. No external substitution or December file edit has been made.

## Output index

- weight_tests.csv, weight_quantiles*.csv, negative_association.csv and negative_by_*.csv contain distribution tests, correlations and subgroup counts. Denominators exclude missing weights.
- coordinates_*.csv, route_check_*.csv, spatial_check.csv and spatial_*.csv contain coordinate checks, reverse medians, route spreads, distance summaries and individual diagnostics.
- validation_coverage.csv and unseen_cities.csv document endpoint and route novelty.
- geo_blocks.csv records exclusions and sample sizes. wg_predictions.csv contains labelled development predictions by load and holdout block.
- weight_scores.csv, geo_scores.csv, weight_day_bootstrap.csv and gain_*.csv contain fold metrics, paired intervals and city gains. Positive city gains favour G3.
