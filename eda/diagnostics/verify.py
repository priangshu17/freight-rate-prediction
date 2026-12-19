"""Check the diagnostic outputs and compare them with the supplied rounded benchmarks."""
import numpy as np
import pandas as pd
from backtest import ROOT, TABLES, SIGNALS, HOLDOUT, design, INPUTS, read_loads, export


def read(name):
    return pd.read_csv(TABLES/(name+".csv"))


def compare(metrics):
    # Reference values are for comparison only, never used for fitting or report scores.
    expected = {
        ("Mar-Aug","mae"): [148.44,102.37,163.06,132.98],
        ("Mar-Aug","rmse"): [611.58,597.86,624.28,614.95],
        ("2025-03","mae"): [146.17,105.77,72.66,66.49],
        ("2025-04","mae"): [150.55,80.88,317.76,307.67],
        ("2025-05","mae"): [152.54,86.13,152.16,91.58],
        ("2025-06","mae"): [230.53,129.32,226.42,120.83],
        ("2025-07","mae"): [119.28,97.00,120.63,99.00],
        ("2025-08","mae"): [92.09,115.76,93.44,116.45],
    }
    rows = []
    for (period,metric), values in expected.items():
        current=metrics[metrics.period==period].set_index("variant")
        for model, reference in zip(SIGNALS,values):
            value=current.loc[model,metric]
            rows.append((period,metric,model,reference,value,value-reference))
    export(pd.DataFrame(rows,columns=["period","metric","variant","preliminary","local","local_minus_preliminary"]),
           "comparison_to_brief")


def verify():
    d=read_loads()
    pred=read("development_predictions")
    scores=read("metrics")
    assert len(scores)==40 and not scores.duplicated(["period","variant"]).any()
    assert len(pred)==pred.load_id.nunique()==29222
    val=d[d.date.between("2025-03-01","2025-08-31")].set_index("load_id")
    assert pred.load_id.tolist()==list(val.index)
    assert pd.to_datetime(pred.date).max()<HOLDOUT
    np.testing.assert_array_equal(pred.posted_rate,val.posted_rate)
    plan=read("calendar")
    assert plan.n_train.tolist()==[9255,19110,28806,38477]
    assert plan.n_eval.tolist()==[9855,9696,9671,9523]
    assert set(pred.fold)=={"F1","F2","F3"}
    for fold in plan[plan.scored].itertuples():
        sample=pred[pred.fold==fold.fold]
        assert len(sample)==fold.n_eval and sample.date.between(fold.eval_start,fold.eval_end).all()
        assert fold.train_end<fold.eval_start
    for row in scores.itertuples():
        g=pred
        if row.level=="month":g=pred[pred.date.str.startswith(row.period)]
        if row.level=="fold":g=pred[pred.fold==row.period]
        signed=g[row.variant].to_numpy()-g.posted_rate.to_numpy()
        assert row.loads==len(signed)
        actual=[np.mean(abs(signed)),np.linalg.norm(signed)/np.sqrt(len(g)),
                np.median(abs(signed)),100*np.sum(abs(signed))/g.posted_rate.sum()]
        np.testing.assert_allclose(actual,[row.mae,row.rmse,row.medae,row.wape_pct],rtol=1e-8)
    # Changing other future rows must not change a training row or the first future row.
    cols=INPUTS+list(SIGNALS["A4"])
    train=d.loc[d.date<"2025-03-01",cols]
    future=d.loc[d.date.between("2025-03-01","2025-04-30"),cols].copy()
    a,b,*_=design(train,future,SIGNALS["A4"])
    future.loc[future.index[1:],["market_index","weight","quote_signal"]]=1e8
    future.loc[future.index[1:],"pickup"]="Unknown city"
    aa,bb,*_=design(train,future,SIGNALS["A4"])
    pd.testing.assert_frame_equal(a,aa)
    pd.testing.assert_series_equal(b.iloc[0],bb.iloc[0])
    m=read("quote_periods").tail(10)
    np.testing.assert_allclose(m.spearman_rpm, [.963,.965,.970,-.963,-.968,.968,-.965,-.022,.967,-.959],
                               atol=.0005)
    old=pd.read_csv(ROOT/"outputs/eda/tables/monthly_signals.csv")
    np.testing.assert_allclose(m.spearman_rpm,old.quote_rho)
    np.testing.assert_allclose(m.sum_median,old.median_sum)
    assert read("quote_weekly").n.sum()==len(d)
    assert len(read("quote_rolling_28d"))==277
    for field,sub in read("quote_subgroups").groupby("field"):
        assert sub.n.sum()==len(d),field
    compare(scores)
    print("Verified calendar boundaries, evaluation IDs, 40 metric rows, preprocessing isolation and descriptive summaries.")


if __name__=="__main__":
    verify()
