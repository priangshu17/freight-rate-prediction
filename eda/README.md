# Freight rate exploration

All shipment statistics use only `data/train_test.csv`. The map adds public reference geography for visual checks. No labels were estimated, no models were fit and no future shipment data entered this analysis.

## Reproduce the analysis

Run from the repository root using Python 3.12. Choose the project interpreter `.venv/Scripts/python.exe` in VS Code. The existing environment is ready. To rebuild on Windows with a Python installation on PATH, run the following commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r eda/requirements.txt -c eda/requirements-lock.txt
.\.venv\Scripts\python.exe eda/analyze.py
.\.venv\Scripts\python.exe eda/verify.py
```

The company requirements remain unchanged. The lock file records tested package versions, including transitive dependencies. No extra GIS package or web service is needed. The charts are sized for the supplied data. Review their observation-specific annotations if the source changes.

## What to open

- [Chart book](../outputs/eda/freight_eda.pdf) contains the descriptive charts. Individual 1920 × 1080 PNGs are in [charts](../outputs/eda/charts/).
- [Route explorer](../outputs/eda/route_explorer.html) opens directly in a browser. Select endpoints, month and equipment. Reverse switches to the opposite direction when present. Switch the basemap points to compare supplied coordinates with approximate city centres. Change the chart axes to compare the same trips by date, mileage or weight.
- [Tables](../outputs/eda/tables/) contain unrounded working summaries to ten significant digits. Use [trip_rates.csv](../outputs/eda/tables/trip_rates.csv) for individual trips. This file and the HTML contain load-level data and outcomes. Keep them local.
- For a short screen recording, charts 03, 12, 17 and 20 cover mileage, geography, the changing quote signal and matched equipment comparisons. The route explorer opens on Lexington → Atlanta.

## Target and pricing

The 48,000 observations cover every day from January through October 2025. The median posted price is $2,030.76 and the mean is $2,373.98. The middle half falls between $1,251.56 and $3,330.75. The 99th percentile is $5,972.83, but the maximum is $25,533. Skewness is 1.90. All rates are positive. There are no exact duplicate records after excluding the ID.

The price distribution has extremes even after dividing by distance. There are 329 trips below $1/mi and 317 above $5/mi. These are descriptive cutoffs. All rates remain in the summaries. Examine these observations before deciding whether a rate is incorrect. See charts 01 and 04, `target_distribution.csv`, `max_rate_trips.csv` and `nearest_mean_examples.csv`. Each mean describes many different mileages. The last file identifies the closest observed price to the group mean without implying there is a single distance corresponding to it.

| Equipment | Loads | Mean price | Mean miles | Mean valid lb | Total valid lb | Mean $/mi | Mean $/lb |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dry Van | 27,202 | $2,271.55 | 1,137.3 | 31,389 | 843,473,567 | 2.115 | 0.07817 |
| Reefer | 12,045 | $2,553.64 | 1,135.1 | 31,432 | 374,296,531 | 2.383 | 0.08740 |
| Flatbed | 8,753 | $2,445.09 | 1,132.5 | 31,475 | 271,569,226 | 2.295 | 0.08371 |

Distance has Pearson correlation 0.909 and Spearman rank correlation 0.976 with price. For Dry Van the average rises from $782.90 below 500 miles to $5,655.52 at 3,000–3,499.9 miles. Mean dollars per mile fall from $2.45 to $1.81. Reefer falls from $2.76 to $2.03 and Flatbed from $2.66 to $1.98. Mileage is in the denominator, so a negative association alone cannot establish a volume discount.

Valid weight has a weak marginal rank association with total price (+0.042) and a stronger one with dollars per mile (+0.199). Weight is also the denominator in dollars per pound. These ratios describe realized prices and do not establish a billing formula. See charts 02–08 and `equipment.csv`, `weight.csv`, `distance.csv`, `weight_distance.csv`. Intervals include the lower bound and exclude the upper bound. Chart 08 uses wider 10,000 lb bands for readability, while the CSV preserves 5,000 lb bands.

## Routes and geography

| Type | Leading pickup | Leading delivery | Busiest directional routes |
|---|---|---|---|
| Dry Van | Oklahoma City (733) | Lexington (677) | Lexington → Kansas City (28) |
| Reefer | Nashville (329) | Fort Wayne (321) | Nashville → Cincinnati and Philadelphia → Cincinnati (13 each) |
| Flatbed | Fort Wayne (235) | Atlanta (217) | Lexington → Atlanta (12) |

Of 4,014 directions, Dry Van has the sole lead on 3,115, Reefer on 311 and Flatbed on 142. The other 446 have tied leaders. These counts do not imply that equipment itself was cargo. Each record describes a load using that equipment.

- All 64 city labels map to exactly one latitude and longitude across both endpoint roles. The reference comparison nevertheless finds 54 more than 50 miles from their assumed centres. The median separation is 126.9 miles. These discrepancies could reflect anonymisation, ambiguity, synthetic geography or other causes. They do not establish which explanation applies.
- No recorded trip is shorter than the great-circle distance between the supplied coordinates. The reference points serve only as a check. Replacing the supplied coordinates could break their relationship with the mileage. For example, Lexington → Atlanta spans 184.9–228.4 recorded miles. The supplied endpoints are about 164.7 straight-line miles apart, versus about 297.0 between the reference points.
- Of 3,947 repeated directions, 3,944 vary in distance. The three constant cases all report 70 miles. The largest spread is 273.5 miles on Los Angeles → Boston (3,069.1–3,342.6). Within equipment, 8,778 of 8,785 repeated route-type groups vary. Pooling reverse directions still gives 2,012 variable distances across 2,013 repeated unordered pairs.
- Lexington → Fort Wayne has 32 historical loads, including 21 Dry Van trips with a mean posted rate of $823.31. Their shipment details vary. This historical average is not a December forecast.

Charts 09–15 and 19 map or compare endpoints. `location_audit.csv` lists both coordinate sets and their separation. `routes.csv` preserves ties. `route_equipment.csv` covers all 10,793 observed combinations. `city_pairs.csv` pools both directions. `pickup.csv`, `delivery.csv`, `monthly_pickup.csv`, `monthly_delivery.csv` and `monthly_route.csv` include counts, prices, miles, valid weights and first and last dates. For exact dates use the trip ledger.

## Dates and matched comparisons

All three equipment types reach their highest mean dollars per mile in June. The Dry Van average moves from $2.01 in January to $2.21 in June and $2.16 in October. The corresponding Reefer values are $2.26, $2.53 and $2.40. Flatbed moves from $2.18 to $2.45 and $2.28. Thursday has the highest median dollars per mile for each type, with a small gap to neighbouring weekdays. Ten months cannot establish recurring annual seasonality. See `daily.csv`, `monthly.csv` and `weekday.csv` (Monday = 0).

For every direction and month with both equipment types, subtract the Dry Van median dollars per mile from the comparison type's median. Each shared direction-month receives one vote. The median difference is +$0.268/mi for Reefer across 5,384 comparisons and +$0.172/mi for Flatbed across 4,160. Differences are positive for 97.9% and 95.2%, respectively. A group may contain only one trip per type. Weight, dates and mileage can differ. This comparison reduces route and month mix differences without isolating a causal equipment premium. See chart 20 and `matched_route_month.csv`.

## Leakage and data quality

1. **Quote signal.** Its overall rank correlation with dollars per mile is +0.091. In January–March, June and September, the monthly value is +0.963 to +0.970. Roughly 96% of quotes in each of those months lie within 0.05 of the unit rate. In April, May, July and October, rank correlations are −0.968 to −0.959. The median of quote plus unit rate is approximately 4.15 with median absolute deviation about 0.02. In August the correlation is −0.022. This near reconstruction and reversal make it a high-risk proxy. It remains unknown which variable was available first. Do not use these observed monthly formulas as features.
2. **Market index.** There are 374 missing entries. Trip-level rank correlation with dollars per mile is +0.180 on available pairs. Across 304 days the mean available index and median unit price across all trips have rank correlation +0.638. Aggregation changes the question. Common time trends can drive co-movement, and these statistics do not establish leakage or pre-quote availability.
3. **Weight.** There are 300 missing and 292 negative values. The raw field and status stay in the ledger. Weight summaries use the 47,408 positive values only. Price per mile covers all 48,000 loads. No sign changes, row deletions, clipping or imputation were applied to the source.
4. **Identifiers and aggregates.** Load IDs increase in date order. They can encode time. Target-derived ratios, route prices and tables here are for diagnosis only. Future use of aggregate target information would require training-only, time-appropriate construction.

Consult charts 16–18 and 21, plus `monthly_signals.csv`, `daily_market.csv`, `schema.csv` and `correlations.csv`. Spearman correlations are Pearson correlations of average ranks after removing incomplete pairs. Feature selection, handling of anomalous rows, the validation design and the evaluation metric remain open.

## Decisions and sources

- Follow the official README during final inference. Fill the supplied December file directly at that stage. The earlier proposal to pass a separate completed file is superseded. This phase changed no company files.
- Direction is primary because reverse shipments can differ. Pair totals remain available to audit the alternative. Dollars per mile and pound are trip-level ratios, averaged equally across eligible trips. Dividing total dollars by total miles would weight longer loads more.
- Maps use [US Atlas v3 state geometry](https://cdn.jsdelivr.net/npm/us-atlas@3/states-10m.json), derived from [2017 Census boundaries](https://github.com/topojson/us-atlas). The offline maps decode state outlines in longitude and latitude and scale the axes for the contiguous US. Lines show endpoints only.
- The reference file takes the first exact trimmed name in [Plotly's US cities CSV](https://raw.githubusercontent.com/plotly/datasets/master/2014_us_cities.csv) with Nashville-Davidson for Nashville. Three supplemental points come from [Birmingham, AL](https://en.wikipedia.org/wiki/Birmingham,_Alabama), [Columbia, SC](https://en.wikipedia.org/wiki/Columbia,_South_Carolina) and [Reno, NV](https://en.wikipedia.org/wiki/Reno,_Nevada). No state or facility ID is provided, so the reference match is an assumption. Coordinate uniqueness is independent of these matches.
