"""Paired W x G x market evaluation. No validation CSV is used here."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from backtest import ROOT, TABLES, HOLDOUT, INPUTS, design, huber, export
from weight_geo import COORDS, spatial, groups, routes, cities, metrics

MODELS=[f"W{w}G{g}M{m}" for w in (1,3) for g in (1,3) for m in (0,1)]
PLAN=[(16,2025),(16,2026),(16,2027),(8,2025),(32,2025)]


def loads():
    d=pd.read_csv(ROOT/"data/train_test.csv",parse_dates=["date"])
    d=d.loc[d.date<HOLDOUT].sort_values(["date","load_id"]).reset_index(drop=True)
    return d.drop(columns="quote_signal")


def splits(d):
    for f in pd.read_csv(TABLES/"calendar.csv").query("scored").itertuples():
        a,b=d[d.date<f.eval_start],d[d.date.between(f.eval_start,f.eval_end)]
        assert a.date.max()<b.date.min()<=b.date.max()<HOLDOUT
        assert (len(a),len(b))==(f.n_train,f.n_eval)
        yield f.fold,a,b


def base(a,b,w=3,market=True):
    features=INPUTS+(["market_index"] if market else [])
    x,z=a[features].copy(),b[features].copy()
    if w==3:
        x.weight=x.weight.abs()
        z.weight=z.weight.abs()
    X,Z,*_=design(x,z,("market_index",) if market else ())
    if w==3:
        X["negative"]=a.weight.lt(0).astype(float)
        Z["negative"]=b.weight.lt(0).astype(float)
    return X,Z


def geo(a,b):
    left,right=spatial(a[INPUTS+COORDS],b[INPUTS+COORDS])
    u=pd.concat([a[COORDS],left],axis=1)
    v=pd.concat([b[COORDS],right],axis=1)
    mu,sd=u.mean(),u.std(ddof=0).replace(0,1)
    return ((u-mu)/sd).to_numpy(),((v-mu)/sd).to_numpy()


def trial(args):
    fold,a,b,size,seed,block=args
    if size:
        pool,index=block
        mask=np.array_split(np.random.default_rng(seed).permutation(pool),len(pool)//size)[index]
        a=a[~a.pickup.isin(mask)&~a.delivery.isin(mask)]
        b=b[b.pickup.isin(mask)|b.delivery.isin(mask)]
        assert not cities(a)&set(mask)
        block=str(index)
    elif block=="route":
        held=np.random.default_rng(seed).choice(sorted(set(routes(a))),routes(a).nunique()//5,replace=False)
        a,b=a[~routes(a).isin(held)],b[routes(b).isin(held)]
        assert cities(b)<=cities(a) and not set(routes(a))&set(routes(b))
    y=(a.posted_rate/a.distance).to_numpy()
    pred=b[["load_id","date"]].assign(fold=fold,block=block,size=size,seed=seed,group=groups(a,b))
    u,v=geo(a,b)
    for w in (1,3):
        for m in (0,1):
            X,Z=base(a,b,w,m)
            for g in (1,3):
                x,z=(X.to_numpy(),Z.to_numpy()) if g==1 else (np.c_[X,u],np.c_[Z,v])
                coef,_=huber(x,y)
                pred[f"W{w}G{g}M{m}"]=(z@coef)*b.distance
    print(fold,size,seed,block,len(pred),flush=True)
    return pred.assign(actual=b.posted_rate)


def run():
    d=loads()
    pool=sorted(cities(next(splits(d))[1]))
    jobs=[]
    for f,a,b in splits(d):
        jobs.extend((f,a,b,0,2025,k) for k in ["time","route"])
        for size,seed in PLAN:
            jobs.extend((f,a,b,size,seed,(pool,i)) for i in range(len(pool)//size))
    with ThreadPoolExecutor(3) as ex:
        p=pd.concat(ex.map(trial,jobs),ignore_index=True)
    assert np.isfinite(p[MODELS]).all().all()
    t=p[p.block=="time"]
    old=pd.read_csv(TABLES/"development_predictions.csv")
    for m in (0,1):
        np.testing.assert_allclose(t[f"W1G1M{m}"],old[f"A{m+1}"],atol=1e-6)
    wg=pd.read_csv(TABLES/"wg_predictions.csv",dtype={"block":str}).set_index(["block","load_id"])
    same=p[p.seed.eq(2025)&p["size"].isin([0,16])].set_index(["block","load_id"])
    assert same.index.is_unique and same.index.difference(wg.index).empty and len(same)==len(wg)
    for g in (1,3):
        np.testing.assert_allclose(same[f"W1G{g}M1"],wg.loc[same.index,f"G{g}"],atol=1e-6)
    np.testing.assert_allclose(t.W3G1M1,wg.loc["time"].loc[t.load_id,"W3"],atol=1e-6)
    export(p,"factor_predictions")
    scores=[]
    for (size,seed),q in p.groupby(["size","seed"]):
        cases=list(q.groupby("group")) if size else [("time",t),("masked",q[q.block=="route"]),*t.groupby("group")]
        for key,h in cases:
            assert h.load_id.is_unique
            scores.extend(dict(size=size,seed=seed,**r) for r in metrics(h,MODELS,key))
    s=pd.DataFrame(scores)
    export(s,"factor_scores")
    wide=s.pivot(index=["size","seed","scope","fold"],columns="model",values="mae")
    for m in (0,1):
        wide[f"interaction_M{m}"]=(wide[f"W3G3M{m}"]-wide[f"W1G3M{m}"])-(wide[f"W3G1M{m}"]-wide[f"W1G1M{m}"])
    export(wide.reset_index(),"factor_effects")
    print(wide.query("fold=='pooled'").round(3).to_string())


if __name__=="__main__":
    run()
