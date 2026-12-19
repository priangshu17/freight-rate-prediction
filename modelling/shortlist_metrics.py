"""Paired diagnostics from saved shortlist predictions, including incomplete-window coverage."""
from .shortlist import *
from .optimise import stats
from itertools import combinations


def main():
    d=pd.read_pickle(OUT/"predictions/shortlist_dev.pkl.gz")
    contexts={"Development":d}
    for m,label in [(9,"Sep-Oct"),(4,"Apr-May"),(6,"Jun-Jul"),(8,"Aug-Sep")]:
        p=OUT/f"predictions/shortlist_{m}.pkl.gz"
        if p.exists():contexts[label]=pd.read_pickle(p)
    if "Sep-Oct" in contexts:contexts["Mar-Oct"]=pd.concat([d,contexts["Sep-Oct"]],verify_integrity=True)
    names=FLAGS+[a+"+"+b for a,b in PAIRS]
    metrics=[]
    corr=[]
    boots=[]
    for label,h in contexts.items():
        extreme=~(h.posted_rate/h.distance).between(1,5)
        masks=[("all","all",np.ones(len(h),bool)),("price","extreme",extreme),("price","ordinary",~extreme),
               ("index","below 1",h.market_index<1),("index","missing",h.market_index.isna()),
               ("route","unseen",~h.known_route),("route","known",h.known_route)]
        van=h.equipment.eq("Dry Van")
        band=van & h.distance.between(300,420)
        masks +=[("analogue","lane",van & h.pickup.eq("Lexington") & h.delivery.eq("Fort Wayne")),
                  ("analogue","band",band),("analogue","weight_band",band & h.weight.abs().between(27000,37000))]
        for key,series in [("start",h.start),("month",h.date.dt.month),("horizon",h.date.dt.month-h.start+1),
                    ("equipment",h.equipment),("distance",pd.cut(h.distance,[0,250,500,1000,1500,2000,np.inf])),
                    ("market",pd.cut(h.market_index,[-np.inf,.9,1,1.1,1.2,np.inf],right=False))]:
            masks.extend((key,str(value),series.eq(value)) for value in series.dropna().unique())
        e=h[names].sub(h.posted_rate,axis=0)
        for group,bucket,mask in masks:
            v=e.loc[mask]
            if v.empty:continue
            y=h.loc[mask,"posted_rate"]
            pct=v.abs().div(y,axis=0)*100
            table=pd.DataFrame(dict(mae=v.abs().mean(),rmse=np.sqrt((v*v).mean()),median_ae=v.abs().median(),
                wape=100*v.abs().sum()/y.sum(),r2=1-v.pow(2).mean()/y.var(ddof=0),mean_error=v.mean(),median_error=v.median(),
                under=100*(v<0).mean(),**{f"within{p}":100*(pct<=p).mean() for p in [1,5,10,15,20]}))
            metrics.append(table.rename_axis("model").reset_index().assign(period=label,group=group,bucket=bucket,n=len(y)))
        for a,b in PAIRS:
            for key,v in [("all",e),("ordinary",e[~extreme]),("extreme",e[extreme])]:
                corr.append(dict(period=label,first=a,second=b,scope=key,pearson=v[a].corr(v[b]),spearman=v[a].corr(v[b],method="spearman")))
        if label in ["Development","Sep-Oct","Mar-Oct"]:
            for candidate,ref in [("log","revised"),("log","original"),("rpm","log"),("restricted","numpy")]+[(a+"+"+b,"log") for a,b in PAIRS]:
                delta=e[candidate].abs()-e[ref].abs()
                rng=np.random.default_rng(2025)
                totals=np.zeros(3000)
                denom=np.zeros(3000)
                for start in h.start.unique():
                    use=h.start==start
                    days=delta[use].groupby(h.date[use]).agg(["sum","count"])
                    n=len(days)
                    ix=((rng.integers(0,n,(3000,(n+6)//7,1))+np.arange(7))%n).reshape(3000,-1)[:,:n]
                    totals+=days["sum"].to_numpy()[ix].sum(axis=1)
                    denom+=days["count"].to_numpy()[ix].sum(axis=1)
                lo,hi=np.percentile(totals/denom,[2.5,97.5])
                boots.append(dict(period=label,candidate=candidate,reference=ref,delta=delta.mean(),lo=lo,hi=hi))
    pd.concat(metrics).to_csv(OUT/"metrics/shortlist_metrics.csv",index=False)
    pd.DataFrame(corr).to_csv(OUT/"comparisons/residual_correlations.csv",index=False)
    pd.DataFrame(boots).to_csv(OUT/"comparisons/shortlist_bootstrap.csv",index=False)


if __name__=="__main__":main()
