"""Retrospective calendar revision. Run python -m modelling.revised from the project root.

The September-October error analysis informed these features. All four windows
are backtests for this revision, not an independent final performance estimate.
The default output directory is separate from the original submission.
"""
import argparse
from pathlib import Path

from . import ROOT
import numpy as np
import pandas as pd
from .features import Blocks
from .final import CONFIG, PRIMARY, DECEMBER, labelled, INPUTS, COORDS
from .models import fit
from .final_metrics import measures
from score import validate_predictions, validate_december

FIELDS = ["load_id"] + INPUTS + COORDS + ["market_index"]


def calendar_features(dates, origin):
    # Use only the requested date and the first training date.
    remaining = (dates + pd.offsets.QuarterEnd(0) - dates).dt.days
    return pd.DataFrame({
        "elapsed_100d": (dates - origin).dt.days / 100.0,
        "last_30d_of_quarter": (1.0 - remaining / 30.0).clip(lower=0.0),
    }, index=dates.index)


def prices(train, future, ablate=False):
    assert train.date.max() < future.date.min()
    assert list(future) == FIELDS
    X, Z = Blocks(train, future.drop(columns="load_id"), restricted=False).design("135", 1)
    origin = train.date.min()
    left = calendar_features(train.date, origin)
    right = calendar_features(future.date, origin)
    cases = {"revised": list(left)}
    if ablate:
        cases.update(original=[], trend_only=["elapsed_100d"],
                     quarter_only=["last_30d_of_quarter"])
    out = future[["load_id", "date"]].copy()
    for name, keys in cases.items():
        x, z = X.join(left[keys]), Z.join(right[keys])
        assert x.columns.equals(z.columns)
        model, _ = fit(CONFIG[PRIMARY], train, x, z)
        out[name] = model(z.to_numpy(), future.distance)
        if not (np.isfinite(out[name]) & (out[name] > 0)).all():
            raise ValueError("Invalid prices for " + name)
    return out


def backtest(data, folder):
    parts = []
    for month in (3, 5, 7, 9):
        start = pd.Timestamp(2025, month, 1)
        train = data[data.date < start]
        test = data[(data.date >= start) & (data.date < start + pd.DateOffset(months=2))]
        pred = prices(train, test[FIELDS], ablate=True)
        pred["actual_rate"] = test.posted_rate
        pred["rpm"] = test.posted_rate / test.distance
        pred["index"] = test.market_index
        pred["window"] = start.strftime("%b") + "-" + (start + pd.DateOffset(months=1)).strftime("%b")
        parts.append(pred)
        print(pred.window.iloc[0], len(train), len(test), flush=True)
    d = pd.concat(parts)
    assert len(d) == 38745 and d.load_id.is_unique
    d.to_csv(folder / "backtest_private.csv", index=False)
    rows = []
    def score(label, g):
        for name in ("original", "trend_only", "quarter_only", "revised"):
            err = g[name] - g.actual_rate
            values = measures(g.assign(signed_error=err,
                                       absolute_percentage_error=100 * err.abs()/g.actual_rate))
            rows.append(dict(period=label, model=name, **values))
    for key, g in d.groupby("window", sort=False):
        score(key, g)
    for key, g in d.groupby(d.date.dt.strftime("%Y-%m")):
        score(key, g)
    score("Mar-Aug", d[d.date.dt.month <= 8])
    score("Mar-Oct", d)
    for label, frame in [("Mar-Oct", d), ("Sep-Oct", d[d.date.dt.month >= 9])]:
        ordinary = frame.rpm.between(1, 5)
        for name, mask in [("ordinary", ordinary), ("extreme", ~ordinary),
                           ("low_index", frame["index"] < 1), ("missing_index", frame["index"].isna())]:
            score(label + "_" + name, frame[mask])
    metrics = pd.DataFrame(rows)
    metrics.to_csv(folder / "comparison.csv", index=False)
    print(metrics.iloc[:16].round(3)[["period", "model", "mae", "median_ae", "rmse"]].to_string(index=False))


def final(data, folder):
    raw = ROOT / "data"
    val = pd.read_csv(raw / "validation.csv", parse_dates=["date"])
    tmpl = pd.read_csv(raw / "validation_predictions_template.csv")
    result = prices(data, val[FIELDS])
    sub = tmpl[["load_id"]].merge(result[["load_id","revised"]], on="load_id",
                                 how="left", validate="one_to_one").rename(columns={"revised":"predicted_rate"})
    assert len(sub) == len(val) == 12000 and sub.load_id.equals(tmpl.load_id)
    validate_predictions(sub)
    chart = pd.read_csv(raw / "december_chart_inputs.csv")
    six = chart[INPUTS].copy()
    six["date"] = pd.to_datetime(six.date)
    # Keep the original restricted model and its training-only city lookup.
    x, z = Blocks(data, six, restricted=True).design("1", 0)
    model, _ = fit(CONFIG[DECEMBER], data, x, z)
    chart["predicted_rate"] = model(z.to_numpy(), six.distance)
    validate_december(chart)
    sub.to_csv(folder / "validation_predictions.csv", index=False)
    chart.to_csv(folder / "december_chart_inputs.csv", index=False)
    print("Trained on", len(data), "loads. Prediction files in", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "revised")
    parser.add_argument("--backtest", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = labelled()
    if args.backtest:
        backtest(data, args.out)
    final(data, args.out)
