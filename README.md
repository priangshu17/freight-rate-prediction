# Freight rate prediction

Predict the total posted price in US dollars for a shipment using information available at quote time. Two frozen models accommodate the different inputs in Spotter's validation and December scenario files.

## Reproduce the submission

Place Spotter's supplied `score.py` in the project root before running inference. The pipeline imports its format validators. The evaluator supplies this file and the original data separately. The detailed report and supporting notes in `interview_prep/` are private interview materials.

From the project root, place the four supplied files as described in [data/README.md](data/README.md). The final command starts from those CSVs and the source in this repository. Python 3.12 was used on Windows.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r modelling/requirements.txt
python -m pip check
python -m modelling.submission
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

Final inference writes validation_predictions.csv in template order and populates the existing December predicted_rate column. Each run backs up existing submission files and the scorer chart under outputs/approved_submission before replacement. The scorer checks both files and generates scorer_results/candidate_december.png. Spotter holds the validation labels.

## Selected models and historical results

Both fits use all 48,000 January–October labels. Training-only transformations include absolute weight with negative and missing indicators, median imputation, spatial clusters, route frequencies and categorical encodings. Both models use weekday, elapsed days since the training origin divided by 100, and a linear ramp in the final 30 days of the quarter. The models exclude quote_signal.

| Model | Development MAE | September–October retrospective MAE |
|---|---:|---:|
| Validation · additive log-RPM Huber, normalised transition 0.10, summed-loss ridge 1, supplied coordinates, shipment and market interactions | $94.33 | $97.20 |
| December · CatBoost absolute loss on RPM, 160 depth-six trees, rate 0.08, L2 3, Bernoulli fraction 1, random strength 1, seed 2025 | $123.59 | $100.09 |

Development comprises three expanding two-month forecasts from March through August (29,222 shipments). The temporal revision was informed by September–October errors, so evaluations on those 9,523 rows are retrospective. Tuned Huber reached $91.92 on development, but the selected untuned revision performed better on all three supplementary windows and September–October. For December, restricted CatBoost improved on the archived NumPy benchmark by $16.41 in development and $8.57 retrospectively. August favoured NumPy. Extreme unit prices remain difficult for both models.

Validation supplies coordinates, including for 1,447 loads involving previously unseen cities. December supplies only the two endpoints, distance, equipment, weight and date. The restricted pipeline obtains coordinates for its fixed cities from the training set. A checkout with the four original company CSVs can run inference without any experimental ledgers.

## Source and local results

| Path | Contents |
|---|---|
| modelling/submission.py | Approved training and inference, input checks, metadata and backup |
| modelling/submission_check.py | Optional historical replay against saved study results |
| modelling/final.py | Original frozen models and shared data-loading helpers |
| modelling/final_evaluate.py, final_metrics.py, final_figures.py | Frozen holdout evaluation, exhaustive error tables and 17 figures |
| modelling/features.py, models.py | Feature construction, target transformations and fitted estimators |
| eda/diagnostics/ | Reusable additive model, histogram booster, geographical transforms and temporal evaluation |
| eda/assets/ | Public geographical reference assets for the exploratory analysis |
| outputs/final/ | Private holdout ledgers, metrics, charts, prediction summaries, coefficients and reproducibility records |

Historical reproduction instructions are in [eda/README.md](eda/README.md), [eda/diagnostics/README.md](eda/diagnostics/README.md) and [modelling/README.md](modelling/README.md). For the final holdout comparison, generate the archived development OOF results first, then run `python -m modelling.final_evaluate` and `python -m modelling.final_figures`. These historical outputs are optional for final inference. The NumPy implementation combines training and evaluation traversal and is reproduced by deterministic retraining.

Historical spatial stress tests assume supplied coordinates for new cities. Extremely priced shipments dominate squared error. Neither an unlabelled input distribution nor successful file validation measures predictive accuracy.
