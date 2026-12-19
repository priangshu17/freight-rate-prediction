"""One fold, one fixed estimator. All public predictions are in dollars."""
from time import perf_counter
import numpy as np
from backtest import huber
from targets import lad,ridge
from target_tree import encode,boost
from .config import HIST,EXTRA


def fit(config,a,X,Z):
    family,target,loss,_=config
    rpm=(a.posted_rate/a.distance).to_numpy()
    scale={"price":a.distance.median(),"log":1/np.median(rpm),"rpm":1.}[target]
    y={"price":a.posted_rate.to_numpy(),"log":np.log(rpm),"rpm":rpm}[target]/scale
    x=X.to_numpy()
    if family=="extra":
        from sklearn.ensemble import ExtraTreesRegressor
        assert loss=="square"
        model=ExtraTreesRegressor(**EXTRA)
    if family=="hist":
        from sklearn.ensemble import HistGradientBoostingRegressor
        model=HistGradientBoostingRegressor(loss="squared_error" if loss=="square" else "absolute_error",**HIST)
    start=perf_counter()
    if family not in ("linear","numpy","extra","hist"):
        from .boosters import external
        model,convert,params=external(family,loss,X.columns)
        start=perf_counter()
        offset=np.median(y) if loss=="huber" else 0.
        model.fit(convert(x),y-offset,**params)
        predict=lambda z:model.predict(convert(z))+offset
        complexity=160 if family.startswith("cat") else 120
    elif family=="linear":
        if loss=="huber":beta,_=huber(x,y)
        elif loss=="absolute":beta,_=lad(x,y,np.ones(len(y)))
        else:beta=ridge(x,y)
        predict=lambda z:z@beta
        complexity=len(beta)
    elif family=="numpy":
        # Archived code performs training and held-out traversal together.
        raw=boost(encode(x,Z.to_numpy()),y,np.ones(len(y)),loss)
        predict=None
        complexity=64
    else:
        model.fit(x,y)
        predict=model.predict
        complexity=len(model.estimators_) if family=="extra" else model.n_iter_
    elapsed=perf_counter()-start

    def dollars(z,miles):
        result=(raw if predict is None else predict(z))*scale
        if target=="log":result=np.exp(result)
        return result if target=="price" else result*np.asarray(miles)

    if family=="linear":
        dollars.coefficients=beta.copy()
    return dollars,dict(seconds=elapsed,scale=scale,complexity=complexity,features=X.shape[1],
                        fused=predict is None)
