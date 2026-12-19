"""Retrospective diagnostics. These outputs never enter the model design matrix."""
import numpy as np
import pandas as pd
from backtest import read_loads, export, HOLDOUT


def diagnostics(d):
    z = d.copy()
    z["rpm"] = z.posted_rate / z.distance
    z["direct_gap"] = z.rpm - z.quote_signal
    z["sum_rpm_quote"] = z.rpm + z.quote_signal
    z["inverse_gap"] = z.sum_rpm_quote - 4.15
    z["month"] = z.date.dt.strftime("%Y-%m")
    z["band"] = pd.cut(z.distance, np.arange(0,4001,500), right=False)
    assert z.band.notna().all() and z.quote_signal.notna().all() and z.rpm.gt(0).all()
    return z


def describe(g):
    q = g.quote_signal
    gap = g.direct_gap.abs()
    relative = gap / g.rpm
    result = dict(n=len(g), direct_median_abs=gap.median(),
                  inverse_median_abs=g.inverse_gap.abs().median(),
                  sum_median=g.sum_rpm_quote.median(),
                  sum_mad=(g.sum_rpm_quote-g.sum_rpm_quote.median()).abs().median(),
                  within_005_pct=100*gap.le(.05).mean())
    for pct in [1,5,10]:
        result[f"within_{pct}pct"] = 100*relative.le(pct/100).mean()
    for col in ["rpm","posted_rate"]:
        result["pearson_"+col] = q.corr(g[col])
        result["spearman_"+col] = q.rank().corr(g[col].rank())
    return result


def group_stats(g):
    if len(g)<3 or g.quote_signal.nunique()<2 or g.rpm.nunique()<2:
        return dict(n=len(g), spearman_rpm=np.nan, pearson_rpm=np.nan)
    return describe(g)


def investigate(d):
    z = diagnostics(d)
    periods = [("all",z), ("Jan-Aug",z[z.date < HOLDOUT]),
               ("Mar-Aug",z[z.date.between("2025-03-01","2025-08-31")]), *z.groupby("month")]
    month = pd.DataFrame([dict(period=k,**describe(g)) for k,g in periods])
    export(month,"quote_periods")
    levels = ["quote_signal","posted_rate","rpm","direct_gap","sum_rpm_quote","inverse_gap"]
    quantiles = [.01,.05,.25,.5,.75,.95,.99]
    distributions = []
    for key,g in periods:
        desc = g[levels].describe(percentiles=quantiles).T.rename_axis("measure").reset_index()
        distributions.append(desc.assign(period=key))
    export(pd.concat(distributions), "quote_distributions")

    weeks = []
    for _,g in z.groupby(z.date.dt.to_period("W-SUN")):
        weeks.append(dict(start=g.date.min(),end=g.date.max(),days=g.date.nunique(),**describe(g)))
    export(pd.DataFrame(weeks),"quote_weekly")
    rolling = []
    for end in pd.date_range(z.date.min()+pd.Timedelta(days=27), z.date.max()):
        start=end-pd.Timedelta(days=27)
        g=z[z.date.between(start,end)]
        assert g.date.nunique()==28
        rolling.append(dict(start=start,end=end,**describe(g)))
    export(pd.DataFrame(rolling),"quote_rolling_28d")

    rows=[]
    for field in ["equipment","band","pickup","delivery"]:
        for (period, value),g in z.groupby(["month",field],observed=True):
            rows.append(dict(field=field, month=period, value=str(value), **group_stats(g)))
    detail=pd.DataFrame(rows)
    export(detail,"quote_subgroups")
    counts=[]
    for (field,period),g in detail.groupby(["field","month"]):
        eligible=g[g.n>=30].dropna(subset=["spearman_rpm"])
        s=eligible.spearman_rpm
        counts.append(dict(field=field,month=period,observed=len(g),eligible=len(eligible),
                           n_loads=eligible.n.sum(),strong_positive=s.ge(.8).sum(),
                           strong_negative=s.le(-.8).sum(),weak=s.abs().lt(.3).sum(),
                           minimum=s.min(),median=s.median(),maximum=s.max()))
    export(pd.DataFrame(counts),"subgroup_summary")
    print(month.round(4).to_string(index=False))


if __name__=="__main__":
    investigate(read_loads())
