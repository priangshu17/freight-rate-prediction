# Company inputs

Place the four original assessment CSVs directly in this directory. Keep their filenames and headers intact.

| File | Role |
|---|---|
| train_test.csv | 48,000 labelled January–October shipments |
| validation.csv | 12,000 unlabelled November–December shipments with supplied coordinates |
| validation_predictions_template.csv | Validation IDs in submission order |
| december_chart_inputs.csv | Fixed 31-day Lexington to Fort Wayne Dry Van scenario |

Running `python -m modelling.submission` from the project root fills the December file's predicted_rate column in place. A byte-for-byte copy of the original blank input is kept under the run’s outputs/approved_submission backup directory. The other three inputs are read-only. All company CSVs and prediction files are excluded from Git.
