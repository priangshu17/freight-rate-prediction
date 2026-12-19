"""Validated development views, forecast origins and December availability checks."""
from . import OUT,ROOT
import numpy as np
import pandas as pd
from factorial import loads,splits,INPUTS,COORDS,groups,cities
from target_transfer import scenarios
from weight_geo import points
from tails import label
from backtest import TABLES


def development():
    d=loads()
    assert d.load_id.is_unique and len(d)==38477 and d.date.max()==pd.Timestamp("2025-08-31")
    assert d.distance.gt(0).all() and d.posted_rate.gt(0).all() and "quote_signal" not in d
    assert len(points(d))==len(cities(d))
    return d


def folds(d,spatial=False):
    pool=sorted(cities(next(splits(d))[1]))
    for f,a,b in splits(d):
        if spatial:
            for tag,u,v in scenarios(a,b,pool):
                if tag!="time":yield f,tag,u,v
        else:yield f,"time",a,b


def holdout_inputs(a,b,restricted=False):
    # Start with exactly the six December inputs. Known cities use a fitted lookup.
    x=b[INPUTS].copy()
    if restricted:
        lookup=points(a).set_index("city")
        for k in COORDS:
            role,dim=k.split("_")
            x[k]=x[role].map(lookup[dim])
        assert x[COORDS].notna().all().all()
        if set(COORDS)<=set(b):np.testing.assert_allclose(x[COORDS],b[COORDS])
    else:x[COORDS]=b[COORDS]
    return x


def evaluation_data():
    parts=[]
    for f,_,a,b in folds(development()):
        holdout_inputs(a,b,True)
        parts.append(b.assign(fold=f,route_status=groups(a,b)))
    h=label(pd.concat(parts)).set_index("load_id")
    assert h.index.is_unique and len(h)==29222
    h["horizon"]=np.where(h.month%2==1,"first","second")
    h["market"]=pd.cut(h.market_index,[-np.inf,.9,1,1.1,1.2,np.inf],right=False).astype(str).replace("nan","missing")
    h["regime"]=np.select([h.market_index.isna(),h.market_index.lt(1)],["missing","below"],"upper")
    return h


def analogues(h):
    chart=pd.read_csv(ROOT/"data/december_chart_inputs.csv",parse_dates=["date"])
    assert chart.date.tolist()==list(pd.date_range("2025-12-01","2025-12-31"))
    for col,val in dict(pickup="Lexington",delivery="Fort Wayne",equipment="Dry Van",weight=32000,distance=360).items():
        assert chart[col].eq(val).all()
    van=h.equipment.eq("Dry Van")
    band=van&h.distance.between(300,420)
    return {"lane":van&h.pickup.eq("Lexington")&h.delivery.eq("Fort Wayne"),"band":band,
            "band_raw":band&h.weight.between(27000,37000),"band_W3":band&h.weight.abs().between(27000,37000)}


def december():
    h=evaluation_data()
    rows=[]
    for family,cols in [("linear",["T2_huber_M0","T6_huber_M0"]),("tree",["T2_square_M0"])]:
        p=pd.read_csv(TABLES/f"target_G3_{family}.csv").set_index("load_id")
        assert p.index.equals(h.index)
        for name,mask in analogues(h).items():
            for col in cols:
                rows.append(dict(scope=name,model=col,n=mask.sum(),mae=(p.loc[mask,col]-h.posted_rate[mask]).abs().mean()))
    s=pd.DataFrame(rows)
    s.to_csv(OUT/"december_check.csv",index=False)
    print(s.to_string(index=False))


if __name__=="__main__":december()
