"""Independent scoring and checks of identity, leakage boundaries and paired uncertainty."""
import numpy as np
import pandas as pd
from backtest import TABLES, ROOT, export, read_loads, HOLDOUT
from weight_geo import SEED, cities, routes, groups, spatial, matrix, INPUTS, COORDS


def verify():
    d=read_loads()
    dev=d[d.date<HOLDOUT]
    p=pd.read_csv(TABLES/"wg_predictions.csv",parse_dates=["date"])
    assert p.date.max()<HOLDOUT and not p.duplicated(["load_id","block"]).any()
    np.testing.assert_allclose(p.actual,dev.set_index("load_id").loc[p.load_id,"posted_rate"])
    plan=pd.read_csv(TABLES/"calendar.csv")
    audit=pd.read_csv(TABLES/"geo_blocks.csv")
    for f in plan[plan.scored].itertuples():
        a=dev[dev.date<f.eval_start]
        b=dev[dev.date.between(f.eval_start,f.eval_end)]
        for block,g in p[p.fold==f.fold].groupby("block"):
            if block=="time":
                train,test=a,b
            elif block=="route":
                held=np.random.default_rng(SEED).choice(sorted(set(routes(a))),routes(a).nunique()//5,replace=False)
                train,test=a[~routes(a).isin(held)],b[routes(b).isin(held)]
                assert not set(routes(train))&set(routes(test))
            else:
                hidden=set(audit[(audit.fold==f.fold)&(audit.block==block)].excluded.item().split("|"))
                train=a[~a.pickup.isin(hidden)&~a.delivery.isin(hidden)]
                test=b[b.pickup.isin(hidden)|b.delivery.isin(hidden)]
                assert not cities(train)&hidden
            assert g.load_id.tolist()==test.load_id.tolist()
            np.testing.assert_array_equal(g.group,groups(train,test))
    fields=INPUTS+COORDS+["market_index"]
    a,b=train[fields],test[fields].copy()
    x,z=matrix(a,b,"G3",spatial(a,b))
    b.loc[b.index[1:],["weight","pickup_lat","distance"]]=[1e6,50,4000]
    b.loc[b.index[1:],"pickup"]="Other"
    xx,zz=matrix(a,b,"G3",spatial(a,b))
    np.testing.assert_allclose(x,xx)
    np.testing.assert_allclose(z[0],zz[0])
    t=p[p.block=="time"]
    masked=p[p.block.str.isnumeric()]
    scopes={"time":t,"all":t,"negative":t[t.weight<0],"positive":t[t.weight>0],
            "missing":t[t.weight.isna()],"route_mask":p[p.block=="route"],
            **dict(tuple(t.groupby("group"))),**dict(tuple(masked.groupby("group")))}
    for file in ["weight","geo"]:
        for r in pd.read_csv(TABLES/(file+"_scores.csv")).itertuples():
            g=scopes[r.scope]
            if r.fold!="pooled":g=g[g.fold==r.fold]
            e=g[r.model]-g.actual
            assert len(g)==r.n==g.load_id.nunique()
            np.testing.assert_allclose([e.abs().mean(),np.sqrt((e**2).mean()),e.abs().median(),e.mean(),
                100*e.abs().sum()/g.actual.sum()],[r.mae,r.rmse,r.medae,r.bias,r.wape],atol=1e-7)
    rng=np.random.default_rng(SEED)
    rows=[]
    for scope in ["negative","all"]:
        g=scopes[scope]
        delta=(g.W3-g.actual).abs()-(g.W1-g.actual).abs()
        days=delta.groupby(g.date).agg(["sum","size"]).reindex(pd.date_range(t.date.min(),t.date.max()),fill_value=0)
        samples=days.to_numpy()[rng.integers(len(days),size=(5000,len(days)))].sum(axis=1)
        lo,hi=np.quantile(samples[:,0]/samples[:,1],[.025,.975])
        rows.append(dict(scope=scope,delta=delta.mean(),lo=lo,hi=hi))
    export(pd.DataFrame(rows),"weight_day_bootstrap")
    print(rows)
    v=pd.read_csv(ROOT/"data/validation.csv")
    unseen=sorted(cities(v)-cities(d))
    coverage=pd.DataFrame([dict(city=k,pickups=v.pickup.eq(k).sum(),deliveries=v.delivery.eq(k).sum()) for k in unseen])
    export(coverage,"unseen_cities")
    print(coverage)
    for name in ["pickup","delivery"]:
        g=scopes[name]
        errors=(g.G1-g.actual).abs()-(g.G3-g.actual).abs()
        per_city=errors.groupby(dev.set_index("load_id").loc[g.load_id,name].to_numpy()).mean()
        print(name,"cities improved",sum(per_city>0),len(per_city))
        export(per_city.rename("G1_minus_G3_mae").rename_axis("city").reset_index(),"gain_"+name)


if __name__=="__main__":
    verify()
