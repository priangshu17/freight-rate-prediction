"""Train only on January–August. Each worker fits both sides of a paired comparison."""
import sys
import os
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from . import OUT
import numpy as np
import pandas as pd
from .features import Blocks
from .models import fit
from .data import folds,development,groups
from .config import STAGES,key

RUNS=OUT/"runs"


def run(job):
    stage,f,tag,a,b,configs=job
    assert a.date.max()<b.date.min() and b.date.max()<pd.Timestamp("2025-09-01")
    name=RUNS/f"{stage}_{f}_{tag}"
    pred=pd.DataFrame(dict(load_id=b.load_id,group=groups(a,b)))
    blocks=Blocks(a,b,tag=="time")
    logs=[]
    for config in configs:
        k=key(config)
        for m in [0,1]:
            out=k+f"_M{m}"
            if not m and "5" in config[3] and key((*config[:3],config[3].replace("5","")))+"_M0" in pred:
                pred[out]=pred[key((*config[:3],config[3].replace("5","")))+"_M0"]
                continue
            X,Z=blocks.design(config[3],m)
            predict,log=fit(config,a,X,Z)
            start=perf_counter()
            pred[out]=predict(Z.to_numpy(),b.distance)
            duration=perf_counter()-start
            logs.append(dict(stage=stage,fold=f,tag=tag,model=k,market=f"M{m}",n=len(a),eval_n=len(b),
                         predict_s=np.nan if log["fused"] else duration,**log))
            assert np.isfinite(pred[out]).all()
        pred[k+"_M2"]=(pred[k+"_M0"]+pred[k+"_M1"])/2
        print(stage,f,tag,k,round(abs(pred[k+"_M1"]-b.posted_rate).mean(),3),flush=True)
    pred.to_csv(str(name)+".csv",index=False)
    pd.DataFrame(logs).to_csv(str(name)+"_fits.csv",index=False)


if __name__=="__main__":
    RUNS.mkdir(exist_ok=True)
    d=development()
    with ProcessPoolExecutor(max_workers=int(os.getenv("FREIGHT_WORKERS","3"))) as pool:
        for stage in sys.argv[1:]:
            jobs=[(stage,*row,STAGES[stage]) for row in folds(d,stage=="D")]
            list(pool.map(run,jobs))
