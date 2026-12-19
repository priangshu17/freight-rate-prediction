"""Score every selected price forecast on exactly the same IDs. No fitting here."""
import sys
import pandas as pd
import numpy as np
from . import OUT
from .data import evaluation_data,analogues,development,folds,groups
from .train import RUNS
from score_targets import scores

BASE="linear_log_huber_1_M1"


def export(df,key):
    df.to_csv(OUT/f"{key}.csv",index=False,float_format="%.12g")


def ledger(stages):
    h=evaluation_data()
    columns={}
    for stage in stages:
        p=pd.concat(pd.read_csv(RUNS/f"{stage}_{f}_time.csv",index_col="load_id") for f in ["F1","F2","F3"])
        assert p.index.equals(h.index) and (p.group==h.route_status).all()
        for k,v in p.drop(columns="group").items():
            if k in columns:np.testing.assert_allclose(columns[k],v)
            columns[k]=v
    p=pd.DataFrame(columns)
    assert np.isfinite(p.to_numpy()).all()
    for k in p.filter(regex="_M2$"):
        np.testing.assert_allclose(p[k],(p[k[:-1]+"0"]+p[k[:-1]+"1"])/2)
    return h,p


def report(stages):
    h,p=ledger(stages)
    results=[]
    for col in ["pooled","fold","month","horizon","equipment","miles","lbs","tail","extreme","market","regime","route_status"]:
        for label,g in ([("all",h)] if col=="pooled" else h.groupby(col)):
            results.append(scores(g.posted_rate.to_numpy(),p.loc[g.index],dict(scope=col,bucket=str(label))))
    for name,mask in analogues(h).items():
        results.append(scores(h.posted_rate[mask].to_numpy(),p.loc[mask].filter(regex="_M0$"),dict(scope="december",bucket=name)))
    s=pd.concat(results)
    export(s,"scores")
    keys=["model","market"]
    monthly=s[s.scope=="month"].pivot(index=keys,columns="bucket",values="mae")
    stats=s[s.scope=="pooled"].set_index(keys).join(pd.DataFrame(dict(worst=monthly.idxmax(axis=1),
               worst_mae=monthly.max(axis=1),monthly_sd=monthly.std(axis=1,ddof=0))))
    for col,bucket,key in [("regime","below","low"),("regime","missing","missing"),("tail","ordinary","ordinary"),
           ("extreme","True","extreme"),("horizon","first","first"),("horizon","second","second"),
           ("route_status","new_route","new_route"),("december","lane","lane"),("december","band_W3","near")]:
        stats[key]=s[(s.scope==col)&(s.bucket==bucket)].set_index(keys).mae
    export(stats.reset_index(),"summary")
    print(stats.mae.unstack().round(3).to_string())
    export(pd.concat([h[["date","fold","posted_rate"]],p],axis=1).reset_index(),"oof")
    fit=pd.concat(pd.read_csv(RUNS/f"{s}_{f}_time_fits.csv") for s in stages for f in ["F1","F2","F3"])
    export(fit,"fits")


def transfer():
    out=[]
    coverage=[]
    for f,tag,a,b in folds(development(),True):
        path=RUNS/f"D_{f}_{tag}.csv"
        scope="masked" if tag=="masked" else tag.rsplit("-",1)[0]
        done=path.exists() and path.with_name(path.stem+"_fits.csv").exists()
        coverage.append(dict(fold=f,design=scope,tag=tag,n=len(b),completed=done))
        if not done:continue
        p=pd.read_csv(path)
        assert p.load_id.tolist()==b.load_id.tolist()
        np.testing.assert_array_equal(p.group,groups(a,b))
        assert len(p.filter(regex="_M2$").columns)==4
        for k in p.filter(regex="_M2$"):
            np.testing.assert_allclose(p[k],(p[k[:-1]+"0"]+p[k[:-1]+"1"])/2)
        out.append(p.assign(fold=f,design=scope,tag=tag,actual=b.posted_rate.to_numpy()))
    coverage=pd.DataFrame(coverage)
    export(coverage,"spatial_coverage")
    if not out:return
    complete=coverage.groupby(["design","fold"]).completed.all()
    p=pd.concat(out)
    cols=p.filter(regex="_M[012]$").columns
    assert np.isfinite(p[cols]).all().all()
    records=[]
    for (design,role),g in p.groupby(["design","group"]):
        assert g.load_id.is_unique
        parts=[(f,h) for f,h in g.groupby("fold") if complete[design,f]]
        if complete[design].all():parts.append(("pooled",g))
        if design=="c16-2025" and complete[design].loc[["F1","F2"]].all():
            parts.append(("F1+F2",g[g.fold!="F3"]))
        for f,h in parts:
            records.append(scores(h.actual.to_numpy(),h[cols],dict(design=design,role=role,fold=f)))
    if records:export(pd.concat(records),"spatial")
    export(p,"spatial_predictions")


def errors(h,p):
    from .config import FINAL,key
    keys=[key(c)+"_M"+str(m) for c in FINAL for m in range(3)]
    refs=[BASE,"linear_log_huber_1_M0","numpy_rpm_square_1_M0","numpy_rpm_square_1_M1"]
    z=p[list(dict.fromkeys(refs+keys))]
    e=z.sub(h.posted_rate,axis=0)
    rows=[]
    for name,mask in [("all",h.month>0),("ordinary",~h.extreme),("below",h.market_index<1)]:
        residual=e[mask]
        export(residual.corr().rename_axis("model").reset_index(),"corr_"+name)
        # Fixed-fit paired circular block bootstrap. Day indices include days without subgroup loads.
        n=h.date.nunique()
        draws=(np.random.default_rng(2025).integers(0,n,(3000,(n+6)//7,1))+np.arange(7))%n
        counts=np.array([np.bincount(i,minlength=n) for i in draws.reshape(3000,-1)[:,:n]],float)
        def daily(v):
            return v.groupby(h.date).sum().reindex(pd.date_range(h.date.min(),h.date.max()),fill_value=0).to_numpy()
        denom=counts@daily(mask.astype(float))
        valid=denom>0
        for ref in refs+["linear_log_huber_135_M1"]:
            delta=residual.abs().sub(residual[ref].abs(),axis=0)
            lo,hi=np.quantile((counts[valid]@daily(delta))/denom[valid,None],[.025,.975],axis=0)
            rows.append(pd.DataFrame(dict(scope=name,reference=ref,model=delta.columns,delta=delta.mean().values,lo=lo,hi=hi)))
    export(pd.concat(rows),"bootstrap")


if __name__=="__main__":
    if sys.argv[1]=="final":
        from .config import TIME_STAGES
        report(TIME_STAGES)
        transfer()
        errors(*ledger(TIME_STAGES))
    else:report(sys.argv[1:])
