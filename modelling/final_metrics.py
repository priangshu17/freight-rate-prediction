"""Retrospective diagnostics on frozen predictions. Residual = prediction minus actual."""
from .final import destination,PRIMARY,DECEMBER
import numpy as np
import pandas as pd
from weight_geo import cities,routes

QUANTILES=[5,10,25,50,75,90,95,99]
THRESHOLDS=[1,5,10,15,20]


def measures(df):
    if df.empty:return {"n":0}
    error=df.signed_error
    ae=error.abs()
    pct=df.absolute_percentage_error
    y=df.actual_rate
    mse=(error**2).mean()
    return dict(n=len(y),mae=ae.mean(),rmse=np.sqrt(mse),mse=mse,median_ae=ae.median(),
        wape=100*ae.sum()/y.sum(),mape=pct.mean(),r2=1-mse/y.var(ddof=0) if y.var(ddof=0)>0 else np.nan,
        mean_error=error.mean(),median_error=error.median(),sd_error=error.std(ddof=0),
        under_pct=100*(error<0).mean(),over_pct=100*(error>0).mean(),
        **{f"within_{p}":100*(pct<=p).mean() for p in THRESHOLDS},
        **{f"{k}_p{p}":v.quantile(p/100) for k,v in [("signed",error),("absolute",ae)] for p in QUANTILES})


def buckets(values,cuts):
    return pd.cut(values,cuts,right=False).astype(str).replace("nan","missing")


def ledger(train,data,values):
    d=data[["load_id","date","pickup","delivery","equipment","distance","weight","market_index","posted_rate"]].copy()
    d=d.rename(columns={"weight":"original_weight","posted_rate":"actual_rate"})
    d["cleaned_weight"]=d.original_weight.abs().fillna(train.weight.abs().median())
    d["predicted_rate"]=values
    d["actual_rpm"]=d.actual_rate/d.distance
    d["predicted_rpm"]=values/d.distance
    d["signed_error"]=values-d.actual_rate
    d["absolute_error"]=d.signed_error.abs()
    d["squared_error"]=d.signed_error**2
    d["absolute_percentage_error"]=100*d.absolute_error/d.actual_rate
    d["weight_was_negative"]=d.original_weight.lt(0)
    d["weight_was_missing"]=d.original_weight.isna()
    d["market_index_was_missing"]=d.market_index.isna()
    d["route"]=routes(d)
    d["route_seen_in_training"]=d.route.isin(routes(train))
    for endpoint in ["pickup","delivery"]:
        d[endpoint+"_seen_in_training"]=d[endpoint].isin(cities(train))
    d["extreme_price_flag"]=~d.actual_rpm.between(1,5)
    d["distance_bucket"]=buckets(d.distance,[0,250,500,1000,1500,2000,np.inf])
    d["weight_bucket"]=buckets(d.original_weight.abs(),[0,20000,30000,40000,np.inf])
    d["market_bucket"]=buckets(d.market_index,[-np.inf,.9,1,1.1,1.2,np.inf])
    d["month"]=d.date.dt.strftime("%B")
    return d


def analyse(model,d):
    subsets=[("all","all",d)]
    for col in ["month","equipment","distance_bucket","weight_bucket","market_bucket","extreme_price_flag",
                "route_seen_in_training","weight_was_negative","weight_was_missing","market_index_was_missing"]:
        subsets.extend((col,k,g) for k,g in d.groupby(col))
    for endpoint in ["pickup","delivery"]:
        subsets.append(("unseen_city",endpoint,d[~d[endpoint+"_seen_in_training"]]))
    subsets.append(("unseen_city","either",d[~(d.pickup_seen_in_training & d.delivery_seen_in_training)]))
    subsets.append(("unseen_city","both",d[~(d.pickup_seen_in_training | d.delivery_seen_in_training)]))
    stats=[dict(model=model,group=group,bucket=key,**measures(part)) for group,key,part in subsets]
    for name,col,ascending in [("absolute","absolute_error",False),("percentage","absolute_percentage_error",False),
                               ("over","signed_error",False),("under","signed_error",True)]:
        d.sort_values(col,ascending=ascending).head(20).to_csv(destination("error_analysis",model+"_top20_"+name+".csv"),index=False)
    route=d.groupby("route").absolute_error.agg(n="size",mae="mean")
    route[route.n>=10].sort_values("mae").to_csv(destination("error_analysis",model+"_routes_min10.csv"))
    return stats


def distributions(train,val,chart):
    rows=[]
    def add(group,key,df,price):
        for unit,v in [("price",df[price]),("rpm",df[price]/df.distance)]:
            if len(v):
                rows.append(dict(group=group,bucket=key,unit=unit,n=len(v),minimum=v.min(),maximum=v.max(),
                    mean=v.mean(),median=v.median(),sd=v.std(ddof=0),
                    **{f"p{p}":v.quantile(p/100) for p in [1,5,25,75,95,99]}))
    add("training","actual",train,"posted_rate")
    add("validation","all",val,"predicted_rate")
    val=val.copy()
    val["unseen_city"]=~(val.pickup.isin(cities(train)) & val.delivery.isin(cities(train)))
    val["negative_weight"]=val.weight.lt(0)
    val["missing_weight"]=val.weight.isna()
    val["missing_index"]=val.market_index.isna()
    val["month"]=val.date.dt.strftime("%B")
    for key in ["equipment","month","unseen_city","negative_weight","missing_weight","missing_index"]:
        for label,g in val.groupby(key):add(key,label,g,"predicted_rate")
    val["predicted_rpm"]=val.predicted_rate/val.distance
    val.drop(columns="quote_signal",errors="ignore").to_csv(destination("predictions","validation_diagnostics.csv"),index=False)
    add("december_chart","all",chart,"predicted_rate")
    for day,g in chart.groupby(pd.to_datetime(chart.date).dt.day_name()):add("weekday",day,g,"predicted_rate")
    pd.DataFrame(rows).to_csv(destination("predictions","distributions.csv"),index=False)
