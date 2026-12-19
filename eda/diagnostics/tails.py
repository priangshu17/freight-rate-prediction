"""Descriptive price checks. Peer diagnostics are never inputs to probes."""
import numpy as np
import pandas as pd
from scipy import stats
from factorial import loads,routes
from backtest import TABLES,export
from probes import LOSSES,MARKETS


def label(d):
    d=d.copy()
    d["month"]=d.date.dt.month
    d["route"]=routes(d)
    d["miles"]=pd.cut(d.distance,[0,250,500,1000,1500,2000,np.inf]).astype(str)
    d["lbs"]=pd.cut(d.weight.abs(),[0,20000,30000,40000,np.inf]).astype(str).replace("nan","missing")
    d["rpm"]=d.posted_rate/d.distance
    d["log_rpm"]=np.log(d.rpm)
    d["tail"]=np.select([d.rpm<1,d.rpm>5],["low","high"],default="ordinary")
    d["extreme"]=d["tail"].ne("ordinary")
    return d


def ledger(d):
    a=pd.read_csv(TABLES/"development_predictions.csv",usecols=["load_id","A1","A2","posted_rate"])
    p=pd.read_csv(TABLES/"probe_predictions.csv",parse_dates=["date"])
    q=d.merge(a,on=["load_id","posted_rate"],validate="1:1").merge(p,on=["load_id","date"],validate="1:1")
    assert len(q)==29222 and q.extreme.sum()==379
    return q


def summary(q,models):
    rows=[]
    for key in ["pooled","fold","month"]:
        for period,g in ([("all",q)] if key=="pooled" else q.groupby(key)):
            for model in models:
                e=g[model]-g.posted_rate
                for scope,t in [("all",g),("ordinary",g[~g.extreme]),("extreme",g[g.extreme]),
                                ("low",g[g["tail"]=="low"]),("high",g[g["tail"]=="high"])]:
                    x=e.loc[t.index]
                    rows.append(dict(level=key,period=period,model=model,scope=scope,n=len(x),
                        mae=x.abs().mean(),rmse=np.sqrt((x*x).mean()),medae=x.abs().median(),
                        wape=100*x.abs().sum()/t.posted_rate.sum(),bias=x.mean(),ae=x.abs().sum(),se=(x*x).sum(),
                        abs_pct=100*x.abs().sum()/e.abs().sum(),sq_pct=100*(x*x).sum()/(e*e).sum()))
    export(pd.DataFrame(rows),"probe_scores")


def peers(d):
    # Exact leave-one-out median, MAD and quartiles. Chunk large fallback groups.
    values=d.rpm.to_numpy()
    result=np.full((len(d),5),np.nan)
    for keys in [["route","equipment"],["equipment","miles","month"],["equipment","miles"]]:
        for idx in d.groupby(keys).indices.values():
            todo=np.flatnonzero(np.isnan(result[idx,0]))
            if len(idx)<5 or not len(todo):continue
            for start in range(0,len(todo),128):
                sub=todo[start:start+128]
                pool=np.broadcast_to(values[idx],(len(sub),len(idx)))
                ref=pool[np.arange(len(idx))[None,:]!=sub[:,None]].reshape(len(sub),-1)
                q1,mid,q3=np.quantile(ref,[.25,.5,.75],axis=1)
                mad=np.median(abs(ref-mid[:,None]),axis=1)
                ok=mad>0
                result[idx[sub[ok]]]=np.c_[mid,mad,q1,q3,np.full(len(sub),len(idx)-1)][ok]
                d.loc[idx[sub[ok]],"peer_source"]=keys[0]+"_"+str(len(keys))
    assert np.isfinite(result).all()
    d[["peer_median","mad","q25","q75","peers"]]=result
    d["relative"]=d.rpm/d.peer_median
    d["modified_z"]=.6745*(d.rpm-d.peer_median)/d.mad
    d["iqr"]=d.q75-d.q25
    export(d[["load_id","route","equipment","rpm","tail","peer_source","peer_median","mad","q25","q75",
              "peers","relative","modified_z","iqr"]],"peer_audit")
    r=d[d.peer_source=="route_2"]
    export(d.groupby(["peer_source","tail"]).relative.describe().reset_index(),"peer_ratios")
    export(d[d.route=="Bakersfield -> Hartford"].query("equipment=='Dry Van'"),"bakersfield")
    rows=[]
    for threshold in (3,3.5,5,8):
        for k,g in d.groupby("tail"):
            rows.append(dict(threshold=threshold,tail=k,n=len(g),flagged=sum(abs(g.modified_z)>threshold)))
    export(pd.DataFrame(rows),"mad_sensitivity")
    print(r.groupby("tail").relative.describe())


def concentration(d):
    rows=[]
    for k in ["month","equipment","miles","lbs","pickup","delivery","route",["route","equipment"]]:
        name=k if isinstance(k,str) else "route_equipment"
        g=d.groupby(k)
        s=g.agg(n=("rpm","size"),extremes=("extreme","sum"),frequency=("extreme","mean"),
                median=("rpm","median"),price=("posted_rate","median"))
        s=s.join(g.rpm.quantile([.01,.25,.75,.99]).unstack()).join(g["tail"].value_counts().unstack(fill_value=0))
        s["iqr"]=s[.75]-s[.25]
        export(s.reset_index(),"price_by_"+name)
        if name=="route_equipment":continue
        if k=="route":
            ids=pd.factorize(d.route)[0]
            def pairs(i):
                n=np.bincount(ids[i])
                return (n*(n-1)//2).sum()
            obs=pairs(d.extreme.values)
            rng=np.random.default_rng(2025)
            p=(1+sum(pairs(rng.choice(len(d),d.extreme.sum(),replace=False))>=obs for _ in range(4999)))/5000
            rows.append(dict(group=k,test="collision",stat=obs,p=p))
        else:
            chi,p,df,exp=stats.chi2_contingency(pd.crosstab(d[k],d.extreme))
            rows.append(dict(group=k,test="chi2",stat=chi,p=p,df=df,min_expected=exp.min()))
    a=pd.DataFrame(rows)
    a["adjusted"]=np.minimum(1,a.p*len(rows))
    export(a,"price_tests")
    print(a)


def discrimination(q):
    rows=[]
    for k,g in [("all",q),*q.groupby("fold")]:
        y=g.extreme.values
        s=g.risk.values
        n=y.sum()
        order=y[np.argsort(-s)]
        ap=(np.cumsum(order)/np.arange(1,len(y)+1))[order].mean()
        auc=stats.mannwhitneyu(s[y],s[~y]).statistic/n/(len(y)-n)
        rows.append(dict(fold=k,n=len(y),prevalence=y.mean(),auc=auc,avg_precision=ap,
             top_decile=order[:len(y)//10].mean(),brier=np.mean((s-y)**2),prior_brier=np.mean((g.prior-y)**2)))
    export(pd.DataFrame(rows),"tail_predictability")
    print(pd.DataFrame(rows))


def paired(q):
    # Circular moving blocks to retain local serial dependence.
    rows=[]
    for model,ref in [(k,"huber") for k in dict.fromkeys(LOSSES+MARKETS) if k!="huber"]+[("A2","A1")]:
        for scope,g in [("all",q),("below",q[q.market_index<1]),("ordinary",q[~q.extreme])]:
            diff=(g[model]-g.posted_rate).abs()-(g[ref]-g.posted_rate).abs()
            days=diff.groupby(g.date).agg(["sum","size"]).reindex(pd.date_range(q.date.min(),q.date.max()),fill_value=0)
            n=len(days)
            start=np.random.default_rng(2025).integers(n,size=(3000,(n+6)//7))
            i=((start[:,:,None]+np.arange(7))%n).reshape(len(start),-1)[:,:n]
            vals=days.to_numpy()[i].sum(axis=1)
            vals=vals[vals[:,1]>0]
            lo,hi=np.quantile(vals[:,0]/vals[:,1],[.025,.975])
            rows.append(dict(model=model,reference=ref,scope=scope,delta=diff.mean(),lo=lo,hi=hi))
    export(pd.DataFrame(rows),"paired_mae")


if __name__=="__main__":
    d=label(loads())
    q=ledger(d)
    summary(q,list(dict.fromkeys(["A1","A2"]+LOSSES+MARKETS)))
    paired(q)
    discrimination(q)
    concentration(d)
    peers(d)
    a=d[["posted_rate","rpm","log_rpm"]]
    s=a.describe(percentiles=[.01,.25,.5,.75,.99]).T
    s["mad"]=(a-a.median()).abs().median()
    s["iqr"]=s["75%"]-s["25%"]
    export(s.reset_index(),"price_distribution")
