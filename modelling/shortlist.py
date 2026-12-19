"""Audit the study, freeze development selections, and backtest the frozen fits."""
from .optimise import OUT, Fold, DEV, plans, labelled, split, routes
from .final_metrics import measures
from importlib.metadata import version
import json
import sys
import platform
import numpy as np
import pandas as pd

FLAGS=["original","revised","log","rpm","cat","restricted","numpy"]
PAIRS=[("log","rpm"),("log","cat"),("log","restricted"),("log","revised")]
LOCK=OUT/"configurations/shortlist.json"


def periods(data, months):
    parts=[]
    for m in months:
        a,b=split(data,m)
        parts.append(b.assign(start=m,known_route=routes(b).isin(routes(a))))
    return pd.concat(parts).set_index("load_id")


def freeze():
    d=periods(labelled(),DEV)
    rows=[]
    by_name={}
    for study in ["primary","cat","restricted"]:
        for i,c in enumerate(plans(study)):
            k=f"{study}_{i:02}"
            rec=json.loads((OUT/"trials"/(k+".json")).read_text())
            assert rec["config"]==c
            by_name[k]=rec
            if rec["status"]=="complete":
                p=pd.read_csv(OUT/"predictions"/(k+".csv.gz")).set_index("load_id").pred
                assert p.index.equals(d.index) and p.index.is_unique and np.isfinite(p).all() and p.gt(0).all()
                np.testing.assert_allclose(abs(p-d.posted_rate).mean(),rec["mae"],atol=1e-8)
            rows.append(dict(study=study,**{k:v for k,v in rec.items() if k not in ("config","timings","monthly","folds")},**c))
    scores=pd.DataFrame(rows)
    scores.to_csv(OUT/"metrics/trial_summary.csv",index=False)
    def best(study,**filters):
        sub=scores[(scores.study==study)&(scores.status=="complete")]
        for k,v in filters.items():sub=sub[sub[k]==v]
        return sub.sort_values("mae").iloc[0].key
    keys=dict(revised="primary_00",log=best("primary",target="log"),rpm=best("primary",target="rpm"),
              cat=best("cat"),restricted=best("restricted"),numpy="restricted_00")
    repro=pd.read_csv(OUT/"reproduction/backtest_private.csv").set_index("load_id")
    d["original"]=repro.original.reindex(d.index)
    for name,k in keys.items():
        d[name]=pd.read_csv(OUT/"predictions"/(k+".csv.gz")).set_index("load_id").pred
    np.testing.assert_allclose(d.revised,repro.revised.reindex(d.index))
    pairs=[]
    for a,b in PAIRS:
        name=a+"+"+b
        d[name]=(d[a]+d[b])/2
        pairs.append((abs(d[name]-d.posted_rate).mean(),name))
    picked=min(pairs)[1]
    # Forward grid scores use weights chosen only from completed earlier OOF windows.
    grid=[]
    a,b=picked.split("+")
    for m in [5,7]:
        earlier=d[d.start<m]
        weights=np.arange(5)/4
        losses=[abs(w*earlier[a]+(1-w)*earlier[b]-earlier.posted_rate).mean() for w in weights]
        w=weights[np.argmin(losses)]
        later=d[d.start==m]
        grid.append(dict(start=m,weight_first=w,n=len(later),mae=abs(w*later[a]+(1-w)*later[b]-later.posted_rate).mean(),
            equal=abs(later[picked]-later.posted_rate).mean(),single=abs(later.log-later.posted_rate).mean()))
    pd.DataFrame(grid).to_csv(OUT/"comparisons/forward_weights.csv",index=False)
    settings=dict(keys=keys,configs={name:by_name[k]["config"] for name,k in keys.items()},ensemble=picked,
        seeds=dict(primary=442,cat=443,restricted=444,estimator=2025),python=platform.python_version(),
        packages={p:version(p) for p in ["numpy","pandas","scipy","catboost"]})
    if LOCK.exists():assert json.loads(LOCK.read_text())==settings
    else:LOCK.write_text(json.dumps(settings,indent=2))
    d.drop(columns="quote_signal",errors="ignore").to_pickle(OUT/"predictions/shortlist_dev.pkl.gz")
    print(keys,picked,sorted(pairs),flush=True)


def retrospective(month):
    settings=json.loads(LOCK.read_text())
    data=labelled()
    d=periods(data,[month])
    for restricted in [False,True]:
        fold=Fold(data,month,restricted)
        for label,c in settings["configs"].items():
            if (label in ["restricted","numpy"])!=restricted:continue
            fitted,_=fold.predict(c)
            assert fitted.load_id.tolist()==list(d.index)
            d[label]=fitted.pred.to_numpy()
        if not restricted:
            c=dict(settings["configs"]["revised"],window=0)
            d["original"]=fold.predict(c)[0].pred.to_numpy()
    for a,b in PAIRS:d[a+"+"+b]=(d[a]+d[b])/2
    d.to_pickle(OUT/f"predictions/shortlist_{month}.pkl.gz")
    print(month,len(d),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="freeze":freeze()
    else:retrospective(int(sys.argv[1]))
