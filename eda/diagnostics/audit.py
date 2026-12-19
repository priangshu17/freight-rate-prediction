"""Descriptive-only audit of supplied records. No transformations exported to fitting."""
import numpy as np
import pandas as pd
from scipy import stats
from weight_geo import cities, routes, points, reference, geometry, groups, SEED, REF
from backtest import read_loads, export, ROOT


def weights(d):
    a=d[d.weight.notna()].copy()
    a["negative"]=a.weight<0
    a["magnitude"]=a.weight.abs()
    a["month"]=a.date.dt.month
    a["route"]=routes(a)
    a["rpm"]=a.posted_rate/a.distance
    tests=[]
    for label,g in [("all",a),*a.groupby("equipment")]:
        x,y=[g.loc[g.negative==flag,"magnitude"].values for flag in (False,True)]
        ks=stats.ks_2samp(x,y,method="asymp")
        smd=(y.mean()-x.mean())/np.sqrt((x.var(ddof=1)+y.var(ddof=1))/2)
        tests.append(dict(equipment=label,n=len(x),neg=len(y),ks=ks.statistic,p=ks.pvalue,
                          smd=smd,wasserstein_lb=stats.wasserstein_distance(x,y)))
    export(pd.DataFrame(tests),"weight_tests")
    print(pd.DataFrame(tests))
    for field in [[],["equipment"]]:
        g=a.groupby(field+["negative"])
        desc=g.magnitude.describe().reset_index()
        for col in ["posted_rate","rpm"]:
            desc[col+"_rho"]=[stats.spearmanr(z.magnitude,z[col]).statistic for _,z in g]
        export(desc,"weight_quantiles"+("_equipment" if field else ""))
        if not field: print(desc.to_string(index=False))
    association=[]
    for key in ["month","equipment","route","pickup","delivery"]:
        counts=a.groupby(key).negative.agg(["size","sum","mean"]).reset_index()
        export(counts,"negative_by_"+key)
        if key in ["month","equipment"]:
            chi,p,df,_=stats.chi2_contingency(pd.crosstab(a[key],a.negative))
            association.append(dict(key=key,chi2=chi,p=p,df=df))
        if key=="route":print("routes with negatives",counts["sum"].gt(0).sum(),counts["sum"].max())
    # Conditional randomisation accounts for repeated values and sparse route cells.
    ids=pd.factorize(a.route)[0]
    values,idx=np.unique(a.magnitude,return_inverse=True)
    end=np.cumsum(np.bincount(idx))
    n=a.negative.sum()
    def collisions(selected):
        c=np.bincount(ids[selected])
        return (c*(c-1)//2).sum()
    observed=collisions(a.negative.values)
    rng=np.random.default_rng(SEED)
    hits=ties=0
    for _ in range(4999):
        sample=rng.choice(len(a),n,replace=False)
        hits+=int(collisions(sample)>=observed)
        ranks=np.searchsorted(np.sort(idx[sample]),np.arange(len(values)),side="right")
        diff=abs(ranks/n-(end-ranks)/(len(a)-n)).max()
        ties+=int(diff>=tests[0]["ks"]-1e-12)
    association.extend([dict(key="same_route_pairs",observed=observed,p=(1+hits)/5000),
                        dict(key="tied_KS",observed=tests[0]["ks"],p=(1+ties)/5000)])
    print(association)
    export(pd.DataFrame(association),"negative_association")


def audit():
    d=read_loads()
    v=pd.read_csv(ROOT/"data/validation.csv")
    weights(d)
    print("new",sorted(cities(v)-cities(d)),v.weight.lt(0).sum(),v.weight.isna().sum())
    print(pd.Series(groups(d,v)).value_counts())
    export(pd.Series(groups(d,v)).value_counts().rename_axis("status").reset_index(name="loads"),"validation_coverage")
    records=[]
    for name,g in [("train",d),("validation",v)]:
        pts=points(g)
        print(name,len(pts),len(cities(g)),g.pickup.nunique(),g.delivery.nunique())
        assert len(pts)==len(cities(g))
        export(pts,"coordinates_"+name)
        base=geometry(g)
        route=g.groupby(["pickup","delivery"]).distance.agg(["size","min","median","max","nunique"])
        route["spread"]=route["max"]-route["min"]
        route["reverse"]=route["median"].reindex(route.index.swaplevel()).values
        both=route.dropna().reset_index().query("pickup<delivery")
        gap=both["median"]-both.reverse
        print("pairs, median absolute gap, signed gap, sign test",len(both),gap.abs().median(),
              gap.median(),stats.binomtest(sum(gap>0),sum(gap!=0)).pvalue)
        print("repeats",sum(route["size"]>1),sum(route["nunique"]>1),route.loc[route["size"]>1,"spread"].median())
        export(route.reset_index(),"route_check_"+name)
        subset=g[g.pickup.isin(REF.index)&g.delivery.isin(REF.index)]
        ref=geometry(pd.concat([reference(subset),subset.distance],axis=1))
        for tag,f in [("supplied",base),("matched_supplied",base.loc[subset.index]),("reference",ref)]:
            dist=g.loc[f.index,"distance"]
            e=f.excess
            records.append(dict(dataset=name,system=tag,n=len(f),pearson=dist.corr(f.straight),
                spearman=dist.rank().corr(f.straight.rank()),shorter=(e<0).sum(),mae=e.abs().mean(),
                mean_relative_pct=100*(e.abs()/dist).mean(),median_ratio=f.ratio.median(),
                p05_ratio=f.ratio.quantile(.05),p95_ratio=f.ratio.quantile(.95)))
            export(f.assign(absolute=e.abs(),relative=e.abs()/dist).describe(
                percentiles=[.01,.05,.25,.50,.75,.95,.99]).reset_index(),"spatial_"+name+"_"+tag)
        export(base.assign(load_id=g.load_id,distance=g.distance),"spatial_rows_"+name)
    assert len(points(pd.concat([d,v])))==len(cities(v)|cities(d))
    export(pd.DataFrame(records),"spatial_check")
    print(pd.DataFrame(records).to_string(index=False))


if __name__=="__main__":
    audit()
