"""Grouped permutation in the fitted design, within outer windows only."""
from . import OUT
from .features import Blocks
from .data import development,folds
from .models import fit
from .evaluate import export
from .config import FINAL,key
import numpy as np
import pandas as pd


def group(k):
    for prefix,label in [("F1_","Spatial"),("F3_","Interactions"),("F4_","History"),
                         ("F5_","Market"),("market_index","Market"),("weekday_","Weekday"),
                         ("equipment_","Equipment"),("pickup_","Cities"),("delivery_","Cities"),
                         ("positive_weight","Weight"),("negative","Weight"),("log2","Mileage"),("hinge","Mileage")]:
        if k.startswith(prefix):return label
    assert k=="intercept"
    return "Intercept"


def run():
    saved=pd.read_csv(OUT/"oof.csv",index_col="load_id")
    results=[]
    for f,tag,a,b in folds(development()):
        blocks=Blocks(a,b,True)
        for cfg,m in [(FINAL[0],1),(FINAL[2],0),(FINAL[3],0)]:
            X,Z=blocks.design(cfg[3],m)
            model=key(cfg)+f"_M{m}"
            predict,_=fit(cfg,a,X,Z)
            z=Z.to_numpy()
            y=b.posted_rate.to_numpy()
            baseline=predict(z,b.distance)
            np.testing.assert_allclose(baseline,saved.loc[b.load_id,model],atol=1e-6)
            labels=np.array([group(k) for k in Z.columns])
            rng=np.random.default_rng(2025)
            for j in range(5):
                order=rng.permutation(len(b))
                for label in sorted(set(labels)-{"Intercept"}):
                    tmp=z.copy()
                    ix=labels==label
                    tmp[:,ix]=z[:,ix][order]
                    diff=abs(predict(tmp,b.distance)-y)-abs(baseline-y)
                    results.append(dict(fold=f,model=model,block=label,repeat=j,n=len(b),total=diff.sum(),delta=diff.mean()))
        print(f,"permutation complete",flush=True)
    s=pd.DataFrame(results)
    export(s,"importance_folds")
    p=s.groupby(["model","block","repeat"])[["n","total"]].sum()
    export((p.total/p.n).groupby(["model","block"]).agg(["mean","std","min","max"]).reset_index(),"importance")


if __name__=="__main__":run()
