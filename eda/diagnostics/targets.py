"""Controlled target experiments. Run 'python targets.py grid' before 'transfer'."""
import os
for name in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:
    os.environ[name]="1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.sparse import csr_matrix
from factorial import loads,splits,base,geo,groups,routes,cities,PLAN
from backtest import TABLES,OUT,INPUTS,export,huber
from probes import ridge
from target_tree import encode,boost

GRID=[(t,k) for t in ("T1","T2","T5","T6") for k in ("square","absolute","huber")]
GRID+=[("T3","absolute"),("T4","square")]
DIR=OUT/"target_runs"


def lad(x,y,w):
    # Minimise ||diag(w)(Xb-y)||_1 + ||b[1:]||^2 / 2. Bound the dual gap.
    rho=40.
    cf=cho_factor(x.T@x+np.diag([0]+[1/rho]*(x.shape[1]-1)))
    X=csr_matrix(x)
    # The unpenalised column can be distance for the matched dollar design.
    normal=x[:,0]
    denominator=normal@w
    r=X@ridge(x,y)-y
    u=np.zeros(len(y))
    for i in range(1,20001):
        beta=cho_solve(cf,X.T@(y+r-u))
        e=X@beta-y
        v=e+u
        u=np.clip(v,-w/rho,w/rho)
        r=v-u
        if i%50==0:
            dual=rho*(u-w*((normal@u)/denominator))
            dual/=max(1,abs(dual/w).max())
            primal=w@abs(e)+.5*(beta[1:]**2).sum()
            lower=-dual@y-.5*((X.T@dual)[1:]**2).sum()
            gap=(primal-lower)/primal
            if gap<1e-5:return beta,gap
    raise RuntimeError((i,gap))


def matrices(a,b,m,g,family):
    x,z=base(a,b,3,m)
    if g==3:
        u,v=geo(a,b)
        x,z=np.c_[x,u],np.c_[z,v]
    else:x,z=x.to_numpy(),z.to_numpy()
    return encode(x,z) if family=="tree" else (x,z)


def estimate(a,b,mat,t,k,family):
    d=a.distance.to_numpy()
    rpm=a.posted_rate.to_numpy()/d
    target={"T1":rpm*d,"T5":np.log(rpm*d),"T6":np.log(rpm)}.get(t,rpm)
    # One normalised unit corresponds to one RPM unit at the typical training load.
    scale={"T1":np.median(d),"T5":1/np.median(rpm),"T6":1/np.median(rpm)}.get(t,1.)
    y=target/scale
    w=d**{"T3":1,"T4":2}.get(t,0)
    w=w/w.mean()
    gap=0
    if family=="tree":
        pred=boost(mat,y,w,k)
    else:
        x,z=mat
        if k=="absolute":beta,gap=lad(x,y,w)
        elif k=="huber":beta,_=huber(x,y)
        else:
            root=np.sqrt(w)
            beta=ridge(x*root[:,None],y*root)
        pred=z@beta
    pred=pred*scale
    if t in ("T5","T6"):pred=np.exp(pred)
    if t not in ("T1","T5"):pred=pred*b.distance.to_numpy()
    assert np.isfinite(pred).all()
    return pred,scale,gap


def trial(job):
    fold,a,b,g,family,m,tests,tag=job
    assert a.date.max()<b.date.min() and b.date.max()<pd.Timestamp("2025-09-01")
    p=b[["load_id"]].assign(group=groups(a,b))
    dest=DIR/f"{tag}_{fold}_G{g}_{family}_M{m}"
    logs=[]
    inputs=b.drop(columns="posted_rate")
    mat=matrices(a,inputs,m,g,family)
    if any(t in ("T5","T6") and k=="square" for t,k in tests):
        last=a.date.dt.month.max()
        inner,cal=a[a.date.dt.month<last],a[a.date.dt.month==last]
        assert inner.date.max()<cal.date.min() and cal.date.max()<b.date.min()
        hold=cal.drop(columns="posted_rate")
        sub=matrices(inner,hold,m,g,family)
    for t,k in tests:
        start=perf_counter()
        name=t+"_"+k
        raw,scale,gap=estimate(a,inputs,mat,t,k,family)
        p[name]=raw
        log=dict(tag=tag,fold=fold,geo=g,family=family,market=m,model=name,scale=scale,
                 delta=.1*scale if k=="huber" else np.nan,gap=gap,seconds=perf_counter()-start,
                 train=len(a),evaluation=len(b))
        if t in ("T5","T6") and k=="square":
            pred,_,_=estimate(inner,hold,sub,t,k,family)
            ratios=cal.posted_rate.to_numpy()/pred
            p[name+"_smear"]=raw*ratios.mean()
            log.update(cal_n=len(cal),smear=ratios.mean(),cal_month=last)
            for j,mask in enumerate([cal.distance<=500,cal.distance.between(500,1500,inclusive="right"),cal.distance>1500]):
                log[f"factor{j}"]=ratios[mask].mean()
                log[f"logvar{j}"]=np.log(ratios[mask]).var()
        logs.append(log)
        print(dest.name,name,round(log["seconds"],2),flush=True)
    p.to_csv(str(dest)+".csv",index=False)
    pd.DataFrame(logs).to_csv(str(dest)+"_fit.csv",index=False)


def run(mode):
    DIR.mkdir(exist_ok=True)
    d=loads()
    jobs=[]
    for f,a,b in splits(d):
        if mode=="grid":
            for fam in ("linear","tree"):
                for m in (0,1):
                    jobs.append((f,a,b,1,fam,m,GRID,"time"))
        else:
            from target_transfer import extra_jobs
            jobs.extend(extra_jobs(f,a,b,d,mode))
    with ProcessPoolExecutor(max_workers=5) as ex:
        list(ex.map(trial,jobs))


if __name__=="__main__":run(sys.argv[1])
