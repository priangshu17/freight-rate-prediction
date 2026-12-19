"""Rebuild paired market scenarios and stratified dollar-scale scores."""
import numpy as np
import pandas as pd
from targets import DIR,export,splits,groups,TABLES,PLAN
from target_stats import data
from target_transfer import SHORT,scenarios,cities


def read(key,f,g,fam,m):
    return pd.read_csv(DIR/f"{key}_{f}_G{g}_{fam}_M{m}.csv")


def forecasts(key,f,g,fam,b):
    frames=[]
    for m in [0,1]:
        p=read(key,f,g,fam,m)
        if key=="time":
            if g==3 or fam=="linear":
                extra=read("extra" if g==3 else "dx",f,g,fam,m)
                for k in extra.columns:
                    if k in p:pd.testing.assert_series_equal(p[k],extra[k])
                    else:p[k]=extra[k]
        assert p.load_id.tolist()==b.load_id.tolist()
        frames.append(p)
    assert frames[0].group.equals(frames[1].group)
    pred=[h.drop(columns=["load_id","group"]) for h in frames]
    pred.append((pred[0]+pred[1])/2)
    out=pd.concat([h.add_suffix(f"_M{j}") for j,h in enumerate(pred)],axis=1)
    assert np.isfinite(out.to_numpy()).all()
    out.index=b.index
    return out,frames[0].group.values


def scores(y,cols,info):
    e=cols.to_numpy()-y[:,None]
    a=abs(e)
    mse=(e*e).mean(axis=0)
    model,scenario=zip(*(k.rsplit("_",1) for k in cols))
    return pd.DataFrame(dict(**info,model=model,market=scenario,n=len(y),mae=a.mean(axis=0),
              rmse=np.sqrt(mse),medae=np.median(a,axis=0),wape=100*a.sum(axis=0)/y.sum(),
              bias=e.mean(axis=0),median_error=np.median(e,axis=0),r2=1-mse/y.var() if y.var()>0 else np.nan,
              negative=(cols.to_numpy()<0).sum(axis=0)))


def bootstrap(h,p,ref,info):
    rows=[]
    losses=p.sub(h.posted_rate,axis=0).abs()
    for name,mask in [("all",h.month>=3),("below",h.market_index<1),("ordinary",~h.extreme)]:
        order=pd.date_range(h.date.min(),h.date.max())
        rng=np.random.default_rng(2025)
        n=len(order)
        draws=(rng.integers(0,n,(3000,(n+6)//7,1))+np.arange(7))%n
        counts=np.array([np.bincount(i,minlength=n) for i in draws.reshape(3000,-1)[:,:n]],float)
        diff=losses.loc[mask].sub((ref[mask]-h.posted_rate[mask]).abs(),axis=0)
        def totals(s):return s.groupby(h.date).sum().reindex(order,fill_value=0).to_numpy()
        denom=counts@totals(mask.astype(float))
        valid=denom>0
        estimates=(counts[valid]@totals(diff))/denom[valid,None]
        lo,hi=np.quantile(estimates,[.025,.975],axis=0)
        rows.append(pd.DataFrame(dict(**info,key=diff.columns,subset=name,delta=diff.mean().values,lo=lo,hi=hi)))
    return rows


def time(d):
    records,intervals=[],[]
    q=pd.read_csv(TABLES/"probe_predictions.csv").set_index("load_id")
    for g in [1,3]:
        for fam in SHORT:
            info=dict(geo=g,family=fam)
            parts=[]
            for f,a,b in splits(d):
                p,role=forecasts("time",f,g,fam,b)
                np.testing.assert_array_equal(role,groups(a,b))
                parts.append((b.assign(fold=f,route_status=role),p))
            h,p=[pd.concat(z) for z in zip(*parts)]
            assert len(h)==29222 and h.load_id.is_unique and h.index.equals(p.index)
            ref=q.loc[h.load_id,"huber"].set_axis(h.index)
            if fam=="linear" and g==1:
                for key,col in [("M0","independent"),("M1","huber"),("M2","blend")]:
                    np.testing.assert_allclose(p["T2_huber_"+key],q.loc[h.load_id,col],atol=1e-6)
            intervals+=bootstrap(h,p,ref,info)
            for k in ["all","fold","month","equipment","miles","tail","extreme","index_band","route_status"]:
                for bucket,r in ([("all",h)] if k=="all" else h.groupby(k)):
                    records.append(scores(r.posted_rate.to_numpy(),p.loc[r.index],dict(**info,group=k,bucket=str(bucket))))
            export(pd.concat([h[["load_id","date","fold","route_status","posted_rate"]],p],axis=1),f"target_G{g}_{fam}")
    s=pd.concat(records)
    export(s,"target_scores")
    export(pd.concat(intervals),"target_bootstrap")
    keys=["geo","family","model","market"]
    m=s[s.group=="month"].pivot(index=keys,columns="bucket",values="mae")
    stats=s[s.group=="all"].set_index(keys).join(pd.DataFrame(dict(worst_month=m.idxmax(axis=1),
          worst_mae=m.max(axis=1),monthly_sd=m.std(axis=1,ddof=0))))
    for key,bucket,name in [("index_band","below","low_index"),("extreme","True","extreme"),("tail","ordinary","ordinary")]:
        stats[name]=s[(s.group==key)&(s.bucket==bucket)].set_index(keys).mae
    export(stats.reset_index(),"target_summary")
    print(stats.reset_index().query("market=='M1' and geo==1")[["family","model","mae","rmse","worst_mae","low_index"]].round(3))


def geographical(d):
    pool=sorted(cities(next(splits(d))[1]))
    all_rows=[]
    for f,a,b in splits(d):
        for tag,u,v in scenarios(a,b,pool):
            if tag=="time":continue
            size,seed=(0,2025) if tag=="masked" else map(int,tag[1:].split("-")[:2])
            group=groups(u,v)
            for g in (1,3):
                out=[]
                for fam in SHORT:
                    p,r=forecasts(tag,f,g,fam,v)
                    np.testing.assert_array_equal(r,group)
                    out.append(p.add_prefix(fam+"-"))
                h=pd.concat(out,axis=1)
                all_rows.append(h.assign(size=size,seed=seed,geo=g,fold=f,role=group,actual=v.posted_rate,load=v.load_id))
    s=pd.concat(all_rows,ignore_index=True)
    cols=[k for k in s if "-" in k]
    records=[]
    for (size,seed,geo,role),h in s.groupby(["size","seed","geo","role"]):
        assert h.load.is_unique
        for fold,z in [("pooled",h),*h.groupby("fold")]:
            records.append(scores(z.actual.to_numpy(),z[cols],dict(size=size,seed=seed,geo=geo,
                   role="masked" if not size else role,fold=fold)))
    export(pd.concat(records),"target_transfer")


if __name__=="__main__":
    d=data()
    time(d)
    geographical(d)
