"""Paired comparisons on existing predictions only. Resample days within forecast windows."""
from . import ROOT
import numpy as np
import pandas as pd
from plots import plt, TEAL, BLUE


def main():
    out = ROOT / "outputs/optimisation"
    frame = pd.read_csv(out / "reproduction/backtest_private.csv", parse_dates=["date"])
    assert frame.load_id.is_unique and len(frame) == 38745
    frame["delta"] = abs(frame.revised-frame.actual_rate) - abs(frame.original-frame.actual_rate)
    rows = []
    for period, subset in [("Development", frame[frame.date.dt.month <= 8]),
                           ("Retrospective", frame[frame.date.dt.month >= 9]),
                           ("Pooled", frame)]:
        rng = np.random.default_rng(2025)
        sums = np.zeros(3000)
        counts = np.zeros(3000)
        for _, window in subset.groupby("window"):
            days = window.groupby("date").delta.agg(["sum", "count"])
            n = len(days)
            starts = rng.integers(0, n, (3000, (n+6)//7, 1))
            indices = ((starts + np.arange(7)) % n).reshape(3000, -1)[:, :n]
            sums += days["sum"].to_numpy()[indices].sum(axis=1)
            counts += days["count"].to_numpy()[indices].sum(axis=1)
        lo, hi = np.quantile(sums/counts, [.025,.975])
        rows.append(dict(period=period,n=len(subset),delta=subset.delta.mean(),lower=lo,upper=hi))
    results = pd.DataFrame(rows)
    results.to_csv(out / "comparisons/revision_bootstrap.csv", index=False)
    print(results.round(3).to_string(index=False))
    metrics = pd.read_csv(out / "reproduction/comparison.csv")
    months = metrics[metrics.period.str.startswith("2025-")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12,5), layout="constrained")
    for axis, metric, title in zip(axes, ["mae", "median_error"], ["Mean absolute error", "Median signed error"]):
        for model, color in [("original", BLUE), ("revised", TEAL)]:
            data = months[months.model == model]
            axis.plot(range(8), data[metric], "o-", color=color, label=model.capitalize())
        axis.axvline(5.5, color="gray", linestyle="--", lw=1)
        axis.set_xticks(range(8), ["Mar","Apr","May","Jun","Jul","Aug","Sep","Oct"])
        axis.set(title=title, ylabel="Dollars per shipment")
        axis.legend(frameon=False)
    fig.suptitle("Calendar revision across four forecast windows", fontsize=17)
    fig.supxlabel("Development through August  ·  September and October are retrospective")
    fig.savefig(out / "figures/revision_monthly.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
