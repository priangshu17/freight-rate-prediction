"""Development-only transformations and retrospective influence diagnostics."""
from scipy import stats
import numpy as np
import pandas as pd
from factorial import loads
from tails import label,ledger
from backtest import export


def data():
    d=label(loads())
    d["T1"]=d.posted_rate
    d["T2"]=d.rpm
    d["T5"]=np.log(d.T1)
    d["T6"]=np.log(d.T2)
    d["index_band"]=np.select([d.market_index.isna(),d.market_index<1],["missing","below"],"upper")
    return d


def influence(q):
    rows=[]
    for name,g in [("below",q[q.market_index<1]),("all",q)]:
        for j in range(2,9):
            h=g[g.month!=j]
            e=h[["independent","huber","blend"]].sub(h.posted_rate,axis=0).abs().mean()
            rows.append(dict(scope=name,omit=j if j>2 else 0,removed=len(g)-len(h),share=1-len(h)/len(g),
                     n=len(h),M0=e.independent,M1=e.huber,M2=e.blend,delta=e.huber-e.independent))
    export(pd.DataFrame(rows),"target_influence")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def describe(d):
    rows=[]
    for key in ["all","miles","month","equipment","tail","index_band"]:
        for bucket,h in ([("all",d)] if key=="all" else d.groupby(key)):
            for scope,g in [("all",h),("ordinary",h[~h.extreme])]:
                if len(g)<3:continue
                for t in ["T1","T2","T5","T6"]:
                    y=g[t]
                    quant=y.quantile([.01,.05,.25,.75,.95,.99])
                    rows.append(dict(target=t,group=key,bucket=bucket,scope=scope,n=len(y),mean=y.mean(),
                       median=y.median(),sd=y.std(),variance=y.var(),minimum=y.min(),maximum=y.max(),
                       skew=y.skew(),excess=y.kurt(),iqr=quant[.75]-quant[.25],mad=(y-y.median()).abs().median(),
                       distance_r=y.corr(g.distance),distance_rho=y.corr(g.distance,"spearman"),
                       index_r=y.corr(g.market_index),index_rho=y.corr(g.market_index,"spearman"),
                       **{f"p{round(k*100)}":v for k,v in quant.items()}))
    s=pd.DataFrame(rows)
    export(s,"target_stats")
    print(s[s.group=="all"].round(4).to_string(index=False))
    rows=[]
    for label_,h in [("all",d),("ordinary",d[~d.extreme])]:
        for t in ["T1","T2","T5","T6"]:
            v=h.groupby("miles")[t].var()
            test=stats.levene(*(g[t] for _,g in h.groupby("miles")),center="median")
            rows.append(dict(scope=label_,target=t,ratio=v.max()/v.min(),brown_forsythe=test.statistic,p=test.pvalue))
    export(pd.DataFrame(rows),"target_variance")


if __name__=="__main__":
    d=data()
    influence(ledger(d))
    describe(d)
