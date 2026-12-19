"""Weight treatments and spatial transfer tests using the frozen A2 learner."""
import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2, vq
from backtest import read_loads, calendar, design, huber, export, ROOT, TABLES, HOLDOUT, INPUTS

ROLES = ["pickup","delivery"]
COORDS = [r+"_"+k for r in ROLES for k in ("lat","lon")]
SEED = 2025
REF = pd.read_csv(ROOT/"eda/assets/city_reference.csv").set_index("city")


def cities(d):
    return set(d.pickup) | set(d.delivery)


def routes(d):
    return d.pickup + " -> " + d.delivery


def points(d):
    return pd.concat([d[[r,r+"_lat",r+"_lon"]].set_axis(["city","lat","lon"], axis=1)
                      for r in ROLES]).drop_duplicates()


def geometry(d):
    a,b,c,e = [np.radians(d[k]) for k in COORDS]
    h = np.sin((c-a)/2)**2 + np.cos(a)*np.cos(c)*np.sin((e-b)/2)**2
    miles = 7917.6*np.arcsin(np.sqrt(h.clip(0,1)))
    assert miles.gt(0).all()
    angle = np.arctan2(np.sin(e-b)*np.cos(c), np.cos(a)*np.sin(c)-np.sin(a)*np.cos(c)*np.cos(e-b))
    return pd.DataFrame(dict(straight=miles,ratio=d.distance/miles,excess=d.distance-miles,
                             lat_diff=c-a,lon_diff=e-b,abs_lat=abs(c-a),abs_lon=abs(e-b),
                             bearing_sin=np.sin(angle),bearing_cos=np.cos(angle)))


def reference(d):
    return pd.DataFrame({r+"_"+k:d[r].map(REF["reference_"+k])
                         for r in ROLES for k in ("lat","lon")})


def groups(train, test):
    p,q = [~test[r].isin(cities(train)) for r in ROLES]
    seen = routes(test).isin(routes(train))
    return np.select([p&q,p,q,~seen],["both","pickup","delivery","new_route"],default="known")


def spatial(train,test):
    # Cluster unique locations only. Coordinates are projected to approximate planar degrees.
    def plane(x):
        return np.asarray(x) * [1,np.cos(np.radians(37))]
    pts=points(train).sort_values("city")
    centers,_=kmeans2(plane(pts[["lat","lon"]]),8,minit="++",iter=30,seed=SEED)
    freq=routes(train).value_counts()
    def transform(d):
        f=geometry(d)
        f["log_route_count"]=np.log1p(routes(d).map(freq).fillna(0))
        for r in ROLES:
            xy=plane(d[[r+"_lat",r+"_lon"]])
            labels=vq(xy,centers)[0]
            for j in range(8):
                f[r+"_cluster"+str(j)]=(labels==j).astype(float)
        return f
    return transform(train),transform(test)


def matrix(train,test,kind,engineered=None):
    a,b=train.copy(),test.copy()
    if kind in ["W2","W3","W3E"]:
        for d in (a,b):
            d["weight"]=d.weight.abs()
    x,z,med,scale=design(a,b,("market_index",))
    if kind=="W3E":
        by_type=a.groupby("equipment").weight.median()
        for m,d in [(x,a),(z,b)]:
            filled=d.weight.fillna(d.equipment.map(by_type)).fillna(med.positive_weight)
            m["positive_weight"]=(filled-a.weight.fillna(med.positive_weight).mean())/scale.positive_weight
    if kind in ["W3","W3E"]:
        x["negative"]=train.weight.lt(0).astype(float)
        z["negative"]=test.weight.lt(0).astype(float)
    if kind=="W4":
        for m in (x,z):m.drop(columns=["positive_weight","positive_weight_unavailable"],inplace=True)
    if kind in ["G2","G3","G4"]:
        left,right=(reference(a),reference(b)) if kind=="G4" else (a[COORDS],b[COORDS])
        if kind=="G3":
            left=pd.concat([left,engineered[0]],axis=1)
            right=pd.concat([right,engineered[1]],axis=1)
        mu,sd=left.mean(),left.std(ddof=0).replace(0,1)
        x=pd.concat([x,(left-mu)/sd],axis=1)
        z=pd.concat([z,(right-mu)/sd],axis=1)
    assert x.columns.equals(z.columns) and not x.isna().any().any() and not z.isna().any().any()
    return x.to_numpy(),z.to_numpy()


def predict(train,test,fold,block):
    features=INPUTS+COORDS+["market_index"]
    a,b=train[features],test[features]
    assert train.date.max()<test.date.min() and test.date.max()<HOLDOUT
    target=(train.posted_rate/train.distance).to_numpy()
    out=test[["load_id","date","weight"]].copy()
    out["fold"],out["block"],out["group"]=fold,block,groups(train,test)
    engineered=spatial(a,b)
    variants=["G1","G2","G3","G4"]
    if block=="time": variants+=["W2","W3","W4","W3E"]
    for k in variants:
        x,z=matrix(a,b,k,engineered)
        beta,_=huber(x,target)
        out[k]=(z@beta)*test.distance
    if block=="time":out["W1"]=out.G1
    out["actual"]=test.posted_rate
    return out


def metrics(d,models,scope):
    rows=[]
    for fold,g in [("pooled",d),*d.groupby("fold")]:
        for model in models:
            err=g[model]-g.actual
            assert np.isfinite(err).all()
            rows.append(dict(scope=scope,fold=fold,model=model,n=len(g),mae=err.abs().mean(),
                             rmse=np.sqrt((err**2).mean()),medae=err.abs().median(),bias=err.mean(),
                             wape=100*err.abs().sum()/g.actual.sum()))
    return rows


def run():
    d=read_loads()
    plan=calendar(d.date)
    dev=d[d.date<HOLDOUT]
    # Freeze blocks using only cities known before the very first origin.
    pool=sorted(cities(dev[dev.date<plan.eval_start.min()]))
    blocks=np.array_split(np.random.default_rng(SEED).permutation(pool),4)
    records,log=[],[]
    for split in plan[plan.scored].itertuples():
        a=dev[dev.date<split.eval_start]
        b=dev[dev.date.between(split.eval_start,split.eval_end)]
        records.append(predict(a,b,split.fold,"time"))
        for i,mask in enumerate(blocks):
            train=a[~a.pickup.isin(mask)&~a.delivery.isin(mask)]
            test=b[b.pickup.isin(mask)|b.delivery.isin(mask)]
            assert not cities(train).intersection(mask)
            records.append(predict(train,test,split.fold,str(i)))
            log.append(dict(fold=split.fold,block=i,excluded="|".join(mask),train=len(train),test=len(test)))
        # Remove a deterministic random fifth of previously seen directional routes.
        known=sorted(set(routes(a)))
        held=np.random.default_rng(SEED).choice(known,len(known)//5,replace=False)
        train=a[~routes(a).isin(held)]
        test=b[routes(b).isin(held)]
        assert cities(test)<=cities(train) and not set(routes(test))&set(routes(train))
        records.append(predict(train,test,split.fold,"route"))
        log.append(dict(fold=split.fold,block="route",excluded=len(held),train=len(train),test=len(test)))
        print(split.fold,"complete",flush=True)
    p=pd.concat(records,ignore_index=True)
    baseline=p[p.block=="time"]
    orig=pd.read_csv(TABLES/"development_predictions.csv").set_index("load_id")
    assert len(baseline)==baseline.load_id.nunique()==29222
    np.testing.assert_allclose(baseline.G1,orig.loc[baseline.load_id,"A2"])
    assert set(baseline.group)=={"known","new_route"}
    export(p,"wg_predictions")
    export(pd.DataFrame(log),"geo_blocks")
    w=[]
    for name,g in [("all",baseline),("negative",baseline[baseline.weight<0]),
                   ("missing",baseline[baseline.weight.isna()]),("positive",baseline[baseline.weight>0])]:
        w+=metrics(g,["W1","W2","W3","W4","W3E"],name)
    geo=[]
    for name,g in [("time",baseline),("route_mask",p[p.block=="route"]),
                   *baseline.groupby("group"),*p[p.block.str.isnumeric()].groupby("group")]:
        assert g.load_id.is_unique
        geo+=metrics(g,["G1","G2","G3","G4"],name)
    for key,records in [("weight",w),("geo",geo)]:
        scores=pd.DataFrame(records)
        export(scores,key+"_scores")
        print(scores.query("fold=='pooled'").pivot(index=["scope","n"],columns="model",values="mae"))


if __name__=="__main__":
    run()
