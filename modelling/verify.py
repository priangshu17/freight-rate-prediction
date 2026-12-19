"""Guard against leakage, verify coverage and reproduce selected archived scores."""
from . import OUT
import pandas as pd
import numpy as np
from .features import Blocks
from .history import historical
from .data import development,folds,evaluation_data,TABLES,INPUTS,COORDS
from .config import key
from .evaluate import ledger


def boundaries():
    d=development()
    f,tag,a,b=next(folds(d))
    # Test labels from the second day in isolation. Day two must be unchanged, day three can change.
    sample=a[a.date<a.date.min()+pd.Timedelta(days=4)].copy()
    v=b.iloc[:500].copy()
    day=sample.date.min()+pd.Timedelta(days=1)
    left,right=historical(sample,v)
    change=sample.copy()
    change.loc[change.date==day,"posted_rate"]*=17
    l2,r2=historical(change,v)
    np.testing.assert_array_equal(left[sample.date<=day],l2[sample.date<=day])
    assert not left[sample.date>day].equals(l2[sample.date>day])
    changed=v.copy()
    changed.posted_rate*=91
    changed.date+=pd.Timedelta(days=10)
    _,r3=historical(sample,changed)
    np.testing.assert_array_equal(right,r3)
    assert left.loc[sample.date==sample.date.min(),"cold"].eq(1).all()
    x1,_=Blocks(sample,v,False).design("14",0)
    x2,_=Blocks(change,v,False).design("14",0)
    np.testing.assert_array_equal(x1[sample.date<=day],x2[sample.date<=day])
    # First future input cannot depend on unrelated future rows.
    alt=v.copy()
    alt.loc[alt.index[1:],["pickup","market_index","weight","distance"]]=["Unknown",98,1,42]
    alt["posted_rate"]=-999
    orig=Blocks(sample,v,False)
    edit=Blocks(sample,alt,False)
    for m in [0,1]:
        x,z=orig.design("12345",m)
        xx,zz=edit.design("12345",m)
        np.testing.assert_allclose(x,xx)
        np.testing.assert_allclose(z.iloc[0],zz.iloc[0])
    # Guard explicit no-market mode.
    removed=Blocks(sample.assign(market_index=np.nan),v.assign(market_index=np.nan),True)
    for h,g in zip(orig.design("12345",0),removed.design("12345",0)):np.testing.assert_allclose(h,g)
    assert not any("posted_rate" in col or "quote" in col for col in x)
    print("Day boundary, frozen history, predictive inputs and market isolation passed.")


def scores():
    from .config import TIME_STAGES,FINAL
    h,p=ledger(TIME_STAGES)
    for family,old,new in [("linear","T6_huber","linear_log_huber"),("linear","T2_huber","linear_rpm_huber"),
                           ("tree","T2_square","numpy_rpm_square")]:
        q=pd.read_csv(TABLES/f"target_G3_{family}.csv",index_col="load_id")
        for m in ("M0","M1","M2"):
            np.testing.assert_allclose(p[new+"_1_"+m],q.loc[h.index,old+"_"+m],atol=1e-6)
    s=pd.read_csv(OUT/"summary.csv")
    for row in s.itertuples():
        y=h.posted_rate
        e=p[row.model+"_"+row.market]-y
        assert row.n==len(h)==29222
        np.testing.assert_allclose([row.mae,row.rmse,row.medae,row.bias,row.median_error,row.wape,row.r2],
           [abs(e).mean(),np.sqrt(e.pow(2).mean()),abs(e).median(),e.mean(),e.median(),
            100*abs(e).sum()/y.sum(),1-e.pow(2).sum()/(y-y.mean()).pow(2).sum()],atol=1e-7)
    q=pd.read_csv(OUT/"spatial_predictions.csv")
    for config in FINAL:
        k=key(config)
        np.testing.assert_allclose(q[k+"_M2"],.5*(q[k+"_M0"]+q[k+"_M1"]))
    print("All pooled metrics, paired market scenarios and archived comparisons passed.")


if __name__=="__main__":
    import sys
    boundaries()
    if "--features" not in sys.argv:scores()
