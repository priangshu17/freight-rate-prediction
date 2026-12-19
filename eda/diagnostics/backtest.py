"""Calendar splits and fixed, additive Huber regression for feature diagnostics."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "eda" / "diagnostics"
TABLES = OUT / "tables"
SIGNALS = {"A1": (), "A2": ("market_index",), "A3": ("quote_signal",),
           "A4": ("market_index", "quote_signal")}
HOLDOUT = pd.Timestamp("2025-09-01")
INPUTS = ["pickup", "delivery", "equipment", "date", "distance", "weight"]
DELTA, RIDGE = 0.10, 1.0


def export(frame, name):
    TABLES.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES / (name + ".csv"), index=False, float_format="%.12g")


def read_loads():
    d = pd.read_csv(ROOT/"data/train_test.csv", parse_dates=["date"])
    assert d.load_id.is_unique and d.date.notna().all() and d.distance.gt(0).all()
    assert d.date.min() == pd.Timestamp("2025-01-01") and d.date.max() == pd.Timestamp("2025-10-31")
    return d.sort_values(["date", "load_id"]).reset_index(drop=True)


def calendar(dates):
    # Half-open intervals avoid accidentally splitting the last calendar day.
    records = []
    for month in (3, 5, 7, 9):
        start = pd.Timestamp(2025, month, 1)
        end = start + pd.DateOffset(months=2)
        train = dates < start
        test = (dates >= start) & (dates < end)
        assert dates[train].max() < dates[test].min()
        records.append(dict(fold=f"F{len(records)+1}" if start < HOLDOUT else "reserved",
                            train_start=dates[train].min(), train_end=dates[train].max(),
                            eval_start=start, eval_end=end-pd.Timedelta(days=1),
                            n_train=train.sum(), n_eval=test.sum(), scored=start < HOLDOUT))
    return pd.DataFrame(records)


def raw_features(x, signals):
    """No target, ID, month lookup, future observations or target aggregates."""
    categories = pd.get_dummies(x[["pickup", "delivery", "equipment"]].assign(
        weekday=x.date.dt.dayofweek.astype(str)), dtype=float)
    # Fixed knots one doubling apart let short trips have steeper price-per-mile slopes.
    log_miles = np.log2(x.distance / 500)
    num = pd.DataFrame({"log2_distance": log_miles,
                        "positive_weight": x.weight.where(x.weight > 0)}, index=x.index)
    for knot in (-2, -1, 0, 1, 2):
        num[f"hinge_{knot}"] = (log_miles - knot).clip(lower=0)
    for column in signals:
        num[column] = x[column]
    return categories, num


def design(train, future, signals):
    cat, num = raw_features(train, signals)
    next_cat, next_num = raw_features(future, signals)
    med = num.median()
    filled = num.fillna(med)
    center, scale = filled.mean(), filled.std(ddof=0).replace(0, 1)
    flags = ["positive_weight"] + (["market_index"] if "market_index" in signals else [])

    def matrix(c, n):
        return pd.concat([pd.Series(1., index=c.index, name="intercept"),
                          c.reindex(columns=cat.columns, fill_value=0.),
                          (n.fillna(med) - center) / scale,
                          n[flags].isna().astype(float).add_suffix("_unavailable")], axis=1)

    a, b = matrix(cat, num), matrix(next_cat, next_num)
    assert a.columns.equals(b.columns) and not a.isna().any().any() and not b.isna().any().any()
    return a, b, med, scale


def huber(x, y):
    """Minimise sum of Huber losses + ridge/2 * sum(non-intercept slopes squared)."""
    penalty = RIDGE * np.eye(x.shape[1])
    penalty[0, 0] = 0
    beta = np.zeros(x.shape[1])
    weights = np.ones(len(y))
    for iteration in range(1, 101):
        xtw = x.T * weights
        new = np.linalg.solve(xtw @ x + penalty, xtw @ y)
        if np.max(np.abs(new-beta)) < 1e-7:
            return new, iteration
        beta = new
        weights = DELTA / np.maximum(DELTA, abs(y-x @ beta))
    raise RuntimeError("Huber solver did not converge")


def run_fold(train, future, fold):
    assert train.date.max() < future.date.min() and future.date.max() < HOLDOUT
    assert "posted_rate" not in future
    pred = future[["load_id", "date"]].copy()
    pred["fold"] = fold
    logs = []
    for variant, signals in SIGNALS.items():
        fields = INPUTS + list(signals)
        x, z, med, scale = design(train[fields], future[fields], signals)
        rpm = (train.posted_rate / train.distance).to_numpy()
        beta, steps = huber(x.to_numpy(), rpm)
        pred[variant] = (z.to_numpy() @ beta) * future.distance
        # Express signal coefficients in their original units for interpretability.
        slopes = {s: beta[x.columns.get_loc(s)] / scale[s] for s in signals}
        logs.append(dict(fold=fold, variant=variant, columns=x.shape[1], iterations=steps,
                         weight_median=med.positive_weight, market_median=med.get("market_index"),
                         market_slope=slopes.get("market_index"), quote_slope=slopes.get("quote_signal")))
    return pred, logs


def score(pred):
    rows = []
    groups = [("overall", "Mar-Aug", pred)]
    groups += [("fold", k, g) for k,g in pred.groupby("fold")]
    groups += [("month", k, g) for k,g in pred.groupby(pred.date.dt.strftime("%Y-%m"))]
    for kind, period, g in groups:
        for model in SIGNALS:
            err = (g[model]-g.posted_rate).abs()
            rows.append(dict(level=kind, period=period, variant=model, loads=len(g),
                             mae=err.mean(), rmse=np.sqrt((err**2).mean()), medae=err.median(),
                             wape_pct=100*err.sum()/g.posted_rate.abs().sum()))
    metrics = pd.DataFrame(rows)
    for col in ["mae","rmse","medae","wape_pct"]:
        base = metrics.groupby(["level","period"])[col].transform("first")
        metrics[col+"_gain_pct_vs_A1"] = 100*(base-metrics[col])/base
    monthly = metrics.query("level=='month'")
    overall = metrics.query("level=='overall'").copy().set_index("variant")
    by_month = monthly.pivot(index="period",columns="variant",values="mae")
    overall["worst_month"] = by_month.idxmax()
    overall["worst_mae"] = by_month.max()
    overall["monthly_mae_sd"] = by_month.std(ddof=0)
    overall["months_better_than_A1"] = by_month.lt(by_month.A1,axis=0).sum()
    return metrics, overall.reset_index()


def evaluate(d):
    plan = calendar(d.date)
    export(plan, "calendar")
    # Even the model loop's working frame ends on Aug 31.
    dev = d.loc[d.date < HOLDOUT]
    predictions, fits = [], []
    for split in plan[plan.scored].itertuples():
        train = dev[dev.date < split.eval_start]
        test = dev[dev.date.between(split.eval_start, split.eval_end)]
        assert (len(train),len(test)) == (split.n_train,split.n_eval)
        out, log = run_fold(train, test.drop(columns="posted_rate"), split.fold)
        out["posted_rate"] = test.posted_rate
        predictions.append(out)
        fits.extend(log)
    pred = pd.concat(predictions, ignore_index=True)
    expected = dev.loc[dev.date >= plan.eval_start.min(),"load_id"]
    assert pred.load_id.tolist() == expected.tolist() and pred.load_id.is_unique
    assert np.isfinite(pred[list(SIGNALS)]).all().all()
    metrics, summary = score(pred)
    export(pred, "development_predictions")
    export(pd.DataFrame(fits), "fit_audit")
    export(metrics, "metrics")
    export(summary, "ablation")
    print(plan.to_string(index=False))
    print(summary.round(4).to_string(index=False))
    print(metrics.pivot(index="period",columns="variant",values="mae").round(3))


if __name__ == "__main__":
    evaluate(read_loads())
