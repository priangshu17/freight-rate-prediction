"""Deterministic budgeted search. Each successful trial writes a resumable OOF ledger."""
from . import ROOT
from .final import labelled, INPUTS, COORDS
from .features import Blocks
from .revised import prices,FIELDS
from target_tree import boost,encode
from weight_geo import routes
from scipy.linalg import solve
from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from time import perf_counter
from pathlib import Path
import json,sys,platform
from importlib.metadata import version

OUT=ROOT/"outputs/optimisation"
for folder in ["trials","predictions","metrics","configurations","comparisons","figures"]:
    (OUT/folder).mkdir(parents=True,exist_ok=True)
DEV=[3,5,7]
BASE=dict(family="huber",target="log",delta=.1,ridge=1.,window=30,power=1.)
CAT=dict(family="cat",target="rpm",loss="RMSE",iterations=160,depth=6,lr=.08,l2=3.,random_strength=1.,subsample=1.,delta=.1,window=30,power=1.)
TREE=dict(family="numpy",target="rpm",rounds=64,depth=3,rate=.1,min_leaf=30,bins=64,window=0,power=1.)


def split(d,m):
    start=pd.Timestamp(2025,m,1)
    return d[d.date<start],d[d.date.between(start,start+pd.DateOffset(months=2),inclusive="left")]


def gate():
    p=OUT/"reproduction"
    old,new=[pd.read_csv(p/k).set_index(["period","model"]) for k in ["reference.csv","comparison.csv"]]
    np.testing.assert_allclose(new,old,rtol=1e-9,atol=1e-8)
    submitted=pd.read_csv(p/"validation_predictions.csv").predicted_rate
    np.testing.assert_allclose([submitted.min(),submitted.mean(),submitted.median(),submitted.max()],
        [163.438741,2394.757520,2076.855738,7060.918163],atol=1e-6,rtol=0)
    rows=[]
    d=labelled()
    for m,expect in zip([4,6,8],[(127.91,87.77),(116.79,97.11),(151.44,88.22)]):
        a,b=split(d,m)
        X,Z=Blocks(a,b[FIELDS],False).design("135",1)
        from .models import fit
        from .final import CONFIG,PRIMARY
        predict,_=fit(CONFIG[PRIMARY],a,X,Z)
        original=predict(Z.to_numpy(),b.distance)
        revised=prices(a,b[FIELDS]).revised
        values=[np.mean(abs(v-b.posted_rate)) for v in [original,revised]]
        np.testing.assert_allclose(values,expect,atol=.006,rtol=0)
        rows.append(dict(start=m,original=values[0],revised=values[1]))
    pd.DataFrame(rows).to_csv(p/"overlap.csv",index=False)
    print("Reference maximum absolute discrepancy",abs(new-old).max().max(),flush=True)


def plans(group):
    rng=np.random.default_rng({"primary":442,"cat":443,"restricted":444}[group])
    log=lambda lo,hi:float(np.exp(rng.uniform(np.log(lo),np.log(hi))))
    result=[]
    if group=="primary":
        for i in range(40):
            # Matched settings across targets to distinguish target and parameter effects.
            if i%2==0:
                pair=BASE if i==0 else dict(BASE,delta=log(.015,.5),ridge=log(.001,1000),
                        window=int(rng.choice([14,21,28,30,35,42,45])),power=float(rng.choice([.5,1,2])))
            result.append(dict(pair,target=["log","rpm"][i%2]))
    if group=="cat":
        result=[CAT]
        for i in range(19):
            result.append(dict(CAT,target=["log","rpm"][i%2],loss=["MAE","Huber","RMSE"][i%3],
                iterations=int(rng.choice([150,240,400,600,800])),depth=int(rng.integers(4,9)),lr=log(.02,.15),
                l2=log(1,50),random_strength=float(rng.uniform(0,5)),subsample=float(rng.choice([.7,.85,1])),delta=log(.03,.3)))
    if group=="restricted":
        result=[TREE,dict(TREE,window=30),BASE,dict(BASE,target="rpm"),CAT,dict(CAT,loss="MAE"),
                dict(BASE,ridge=.1),dict(BASE,delta=.05),dict(CAT,target="log",loss="MAE")]
        for i in range(7):
            result.append(dict(TREE,window=30,rounds=int(rng.choice([32,64,96,128,192])),
                depth=int(rng.choice([2,3,4,5])),rate=log(.03,.2),min_leaf=int(rng.choice([15,30,50,100])),bins=int(rng.choice([32,64,128]))))
    return result


class Fold:
    def __init__(self,d,m,restricted):
        self.a,self.b=split(d,m)
        a,b=self.a,self.b
        cols=INPUTS if restricted else INPUTS+COORDS+["market_index"]
        self.X,self.Z=Blocks(a,b[cols],restricted).design("1" if restricted else "135",int(not restricted))
        self.rpm=(a.posted_rate/a.distance).to_numpy()
        self.origin=a.date.min()
        self.freq=routes(b).isin(routes(a)).to_numpy()
        self.start=m
        self.cache_key=None

    def design(self,c):
        key=(c["window"],c["power"])
        if self.cache_key!=key:
            def matrix(frame,base):
                if not key[0]:return base.to_numpy()
                date=frame.date
                left=(date+pd.offsets.QuarterEnd(0)-date).dt.days
                return np.column_stack([base,(date-self.origin).dt.days/100,(1-left/key[0]).clip(lower=0)**key[1]])
            self.cached=(matrix(self.a,self.X),matrix(self.b,self.Z))
            self.cache_key=key
        return self.cached

    def predict(self,c):
        X,Z=self.design(c)
        scale=1/np.median(self.rpm) if c["target"]=="log" else 1.
        y=np.log(self.rpm)/scale if c["target"]=="log" else self.rpm
        start=perf_counter()
        steps=0
        if c["family"]=="huber":
            beta=np.zeros(X.shape[1])
            w=np.ones(len(y))
            for steps in range(1,101):
                xtw=X.T*w
                gram=xtw@X
                gram.flat[::len(beta)+1]+=c["ridge"]
                gram[0,0]-=c["ridge"]
                new=solve(gram,xtw@y,assume_a="pos",check_finite=False)
                if np.max(abs(beta-new))<1e-7:break
                beta=new
                w=c["delta"]/np.maximum(c["delta"],abs(y-X@beta))
            else:raise ValueError("IRLS did not converge in 100 iterations")
            trained=perf_counter()
            raw=Z@new
        elif c["family"]=="cat":
            loss=c["loss"]
            center=np.median(y) if loss=="Huber" else 0.
            sampling={} if c==CAT else dict(bootstrap_type="Bernoulli",subsample=c["subsample"])
            model=CatBoostRegressor(iterations=c["iterations"],depth=c["depth"],learning_rate=c["lr"],
                l2_leaf_reg=c["l2"],random_strength=c["random_strength"],**sampling,
                loss_function=f"Huber:delta={c['delta']}" if loss=="Huber" else loss,
                thread_count=2,random_seed=2025,allow_writing_files=False,verbose=False)
            model.fit(X,y-center)
            trained=perf_counter()
            raw=model.predict(Z)+center
        else:
            raw=boost(encode(X,Z,bins=c["bins"]),y,np.ones(len(y)),"square",
                      **{k:c[k] for k in ["depth","rate","rounds","min_leaf"]})
            trained=perf_counter()
        raw=raw*scale
        pred=(np.exp(raw) if c["target"]=="log" else raw)*self.b.distance.to_numpy()
        if not (np.isfinite(pred)&(pred>0)).all():raise ValueError("Invalid prediction")
        b=self.b
        rows=b[["load_id","date","equipment","distance","weight","market_index","posted_rate","pickup","delivery"]].copy()
        rows["pred"]=pred
        rows["start"]=self.start
        rows["known_route"]=self.freq
        return rows,dict(start=self.start,train_s=trained-start,predict_s=None if c["family"]=="numpy" else perf_counter()-trained,iterations=steps)


def stats(d):
    e=d.pred-d.posted_rate
    ae=abs(e)
    pct=ae/d.posted_rate
    extreme=~(d.posted_rate/d.distance).between(1,5)
    monthly=ae.groupby(pd.to_datetime(d.date).dt.month).mean()
    return dict(n=len(d),mae=ae.mean(),rmse=np.sqrt((e**2).mean()),median_ae=ae.median(),wape=100*ae.sum()/d.posted_rate.sum(),
        mean_error=e.mean(),median_error=e.median(),worst_month=monthly.max(),monthly_sd=monthly.std(ddof=0),
        ordinary=ae[~extreme].mean(),extreme=ae[extreme].mean(),low=ae[d.market_index<1].mean(),
        within5=100*(pct<=.05).mean(),within10=100*(pct<=.1).mean(),under=100*(e<0).mean(),
        monthly=monthly.to_dict(),folds=ae.groupby(d.start).mean().to_dict())


def run(group):
    folds=[Fold(labelled(),m,group=="restricted") for m in DEV]
    for i,c in enumerate(plans(group)):
        key=f"{group}_{i:02}"
        record=OUT/"trials"/(key+".json")
        if record.exists():continue
        result=dict(key=key,config=c)
        start=perf_counter()
        try:
            parts=[fold.predict(c) for fold in folds]
            oof=pd.concat([p for p,_ in parts])
            assert oof.load_id.is_unique and len(oof)==29222
            result.update(stats(oof),timings=[t for _,t in parts],status="complete")
            oof[["load_id","pred"]].to_csv(OUT/"predictions"/(key+".csv.gz"),index=False)
        except (ValueError,np.linalg.LinAlgError,RuntimeError) as ex:
            result.update(status="failed",reason=str(ex))
        result["seconds"]=perf_counter()-start
        tmp=record.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,indent=2),encoding="utf8")
        tmp.replace(record)
        print(key,result.get("mae",result.get("reason")),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="gate":gate()
    else:run(sys.argv[1])
