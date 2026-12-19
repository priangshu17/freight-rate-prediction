"""Reconstruct split membership, validate ledgers and add sensitivity checks."""
import numpy as np
import pandas as pd
from scipy import stats
from factorial import loads,splits,base,geo,MODELS,cities,routes,groups,PLAN
from tails import label,ledger
from probes import bounds
from backtest import TABLES,export


def tab(name):
    return pd.read_csv(TABLES/(name+".csv"))


def verify(d,q):
    p=pd.read_csv(TABLES/"factor_predictions.csv",dtype={"block":str})
    pool=sorted(cities(next(splits(d))[1]))
    assert len(p.groupby(["fold","size","seed","block"]))==3*(2+sum(64//size for size,_ in PLAN))
    for f,a,b in splits(d):
        assert b.load_id.tolist()==q[q.fold==f].load_id.tolist()
        y=a.rpm
        lo,hi=bounds(y)
        log=tab("probe_fits").set_index("fold").loc[f]
        assert log.relative_gap<1e-5 and log.removed==sum(~y.between(lo,hi))
        for (size,seed,block),h in p[p.fold==f].groupby(["size","seed","block"]):
            if size:
                mask=np.random.default_rng(seed).permutation(pool).reshape(-1,size)[int(block)]
                train=a[~a.pickup.isin(mask)&~a.delivery.isin(mask)]
                test=b[b.pickup.isin(mask)|b.delivery.isin(mask)]
                assert not cities(train)&set(mask)
            elif block=="route":
                held=np.random.default_rng(seed).choice(sorted(set(a.route)),a.route.nunique()//5,replace=False)
                train,test=a[~a.route.isin(held)],b[b.route.isin(held)]
                assert not set(train.route)&set(test.route)
            else:train,test=a,b
            assert test.load_id.tolist()==h.load_id.tolist()
            np.testing.assert_array_equal(h.group,groups(train,test))
            np.testing.assert_allclose(h.actual,test.posted_rate)
        # Training features and the first future row should be invariant to other future rows.
        c=b.copy()
        c.loc[c.index[1:],["weight","market_index","distance","delivery_lon"]]=[99999,7,7500,99]
        c.loc[c.index[1:],"pickup"]="unseen"
        for fn in [base,geo]:
            x,z=fn(a,b)
            u,v=fn(a,c)
            np.testing.assert_allclose(x,u)
            np.testing.assert_allclose(np.asarray(z)[0],np.asarray(v)[0])
    for (size,seed),g in p.groupby(["size","seed"]):
        for scope,h in (list(g.groupby("group")) if size else [("time",g[g.block=="time"]),("masked",g[g.block=="route"]),*g[g.block=="time"].groupby("group")]):
            s=tab("factor_scores").query("size==@size and seed==@seed and scope==@scope and fold=='pooled'").set_index("model").loc[MODELS]
            assert h.load_id.is_unique and (s.n==len(h)).all()
            np.testing.assert_allclose(s.mae,h[MODELS].sub(h.actual,axis=0).abs().mean())
    for row in tab("probe_scores").itertuples():
        g=q if row.level=="pooled" else q[q[row.level].astype(str)==row.period]
        if row.scope!="all":
            g=g[g.extreme] if row.scope=="extreme" else g[g["tail"]==row.scope]
        e=g[row.model]-g.posted_rate
        assert row.n==len(g)
        np.testing.assert_allclose([row.mae,row.rmse],[e.abs().mean(),np.linalg.norm(e)/np.sqrt(len(e))])
    assert q.date.max()==pd.Timestamp("2025-08-31")
    print("Fold membership, geography, labels, metrics and feature isolation passed.")


def sensitivity(q):
    for_th=[]
    e=(q.A2-q.posted_rate).abs()
    for l,h in [(.8,6),(1,5),(1.2,4),(1.5,3.5)]:
        i=~q.rpm.between(l,h)
        for_th.append(dict(lo=l,hi=h,n=sum(i),abs_pct=e[i].sum()/e.sum()*100,sq_pct=(e[i]**2).sum()/(e**2).sum()*100))
    export(pd.DataFrame(for_th),"tail_cutoffs")
    rows=[]
    for k,g in q.groupby("tail"):
        r=g.posted_rate/g.A2
        rows.append(dict(tail=k,n=len(g),median=r.median(),q05=r.quantile(.05),q95=r.quantile(.95),
            abs_gap_rho=(g.posted_rate-g.A2).abs().corr(g.A2,"spearman"),ratio_rho=r.corr(g.A2,"spearman")))
    export(pd.DataFrame(rows),"multipliers")
    print(rows)
    # Within F3, compare the same frozen estimator on common 0.025-wide index cells.
    m=q[q.fold.eq("F3")&q.market_index.notna()].copy()
    m["band"]=np.floor(m.market_index*40)/40
    m["error"]=(m.A2-m.posted_rate)/m.distance
    m["dollars"]=m.A2-m.posted_rate
    a=m.groupby(["band","month"]).agg(n=("load_id","size"),days=("date","nunique"),
             rpm_error=("error","median"),dollars=("dollars","median")).unstack()
    a=a[a.n.ge(30).all(axis=1)].copy()
    a.columns=[k+str(j) for k,j in a.columns]
    a["delta"]=a.rpm_error8-a.rpm_error7
    export(a.reset_index(),"common_support")
    print(a.round(4).to_string())


if __name__=="__main__":
    d=label(loads())
    q=ledger(d)
    sensitivity(q)
    verify(d,q)
