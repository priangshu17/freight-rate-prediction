"""Small training-only loss and market probes on W3 + G1."""
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.sparse import csr_matrix
from scipy.special import expit
from scipy.optimize import minimize
from factorial import loads,splits,base,geo
from backtest import TABLES,ROOT,huber,export,INPUTS

LOSSES=["square","absolute","huber","exclude","winsor","log"]
MARKETS=["independent","huber","spline","shrink","blend","weekday","trend","trend_market","no_flag"]


def ridge(x,y):
    return np.linalg.solve(x.T@x+np.diag([0]+[1]*(x.shape[1]-1)),x.T@y)


def lad(x,y):
    # ADMM for sum |Xb-y| + ||b[1:]||^2 / 2, with a feasible dual lower bound.
    rho=40.
    cf=cho_factor(x.T@x+np.diag([0]+[1/rho]*(x.shape[1]-1)))
    beta,_=huber(x,y)
    X=csr_matrix(x)
    r=X@beta-y
    u=np.zeros(len(y))
    for i in range(1,15001):
        beta=cho_solve(cf,X.T@(y+r-u))
        e=X@beta-y
        v=e+u
        u=np.clip(v,-1/rho,1/rho)
        r=v-u
        if i%25==0:
            dual=rho*(u-u.mean())
            dual/=max(1,abs(dual).max())
            primal=abs(e).sum()+.5*(beta[1:]**2).sum()
            lower=-dual@y-.5*((X.T@dual)[1:]**2).sum()
            gap=(primal-lower)/primal
            if gap<1e-5:
                return beta,i,gap
    raise RuntimeError((i,gap))


def probability(x,z,t):
    # Regularised logistic diagnostic. Only past labels supply the binary response.
    def obj(b):
        s=X@b
        return (np.logaddexp(0,s).sum()-s@t+5*(b[1:]**2).sum(),
                X.T@(expit(s)-t)+10*np.r_[0,b[1:]])
    X=csr_matrix(x)
    fit=minimize(obj,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True,options={"maxiter":500})
    assert fit.success
    return expit(z@fit.x)


def bounds(y):
    # Outer fences in training log RPM, robust to a long upper price tail.
    l,h=np.quantile(np.log(y),[.25,.75])
    return np.exp([l-3*(h-l),h+3*(h-l)])


def run():
    all_p,logs=[],[]
    for f,a,b in splits(loads()):
        y=(a.posted_rate/a.distance).to_numpy()
        lo,hi=bounds(y)
        keep=(y>=lo)&(y<=hi)
        p=b[["load_id","date"]].assign(fold=f)
        x,z=base(a,b)
        X,Z=x.to_numpy(),z.to_numpy()
        def fit(name,u,v,target=y):
            beta,_=huber(np.asarray(u),target)
            p[name]=(np.asarray(v)@beta)*b.distance
        fit("huber",X,Z)
        p["square"]=(Z@ridge(X,y))*b.distance
        beta,steps,gap=lad(X,y)
        p["absolute"]=(Z@beta)*b.distance
        print(f,steps,gap,flush=True)
        fit("exclude",*base(a[keep],b),y[keep])
        fit("winsor",X,Z,np.clip(y,lo,hi))
        p["log"]=np.exp(Z@ridge(X,np.log(y)))*b.distance
        # Match the six December fields exactly.
        u,v=base(a[INPUTS],b[INPUTS],market=False)
        fit("independent",u,v)
        fit("no_flag",x.drop(columns="market_index_unavailable"),z.drop(columns="market_index_unavailable"))
        p["blend"]=(p.huber+p.independent)/2
        # Scaling down one standardised column increases its ridge penalty to n.
        def extend(kind):
            left,right=x.copy(),z.copy()
            for m,d in [(left,a),(right,b)]:
                if kind=="spline":
                    for j,k in enumerate(x.market_index.quantile([.25,.5,.75])):
                        m[f"hinge{j}"]=(m.market_index-k).clip(lower=0)
                if kind=="shrink":
                    m["market_index"]/=np.sqrt(len(x))
                if kind=="weekday":
                    for k in range(1,7):
                        m[f"day{k}"]=m.market_index*d.date.dt.dayofweek.eq(k)
                if kind.startswith("trend"):
                    m["t"]=(d.date-a.date.min()).dt.days/60
                    if kind=="trend_market":
                        m["tm"]=m.t*m.market_index
            fit(kind,left,right)
        for kind in ["spline","shrink","weekday","trend","trend_market"]:
            extend(kind)
        g,h=geo(a,b)
        flag=~((y>=1)&(y<=5))
        p["risk"]=probability(np.c_[X,g],np.c_[Z,h],flag.astype(float))
        p["prior"]=flag.mean()
        logs.append(dict(fold=f,n=len(y),lo=lo,hi=hi,removed=sum(~keep),lad_steps=steps,relative_gap=gap))
        all_p.append(p)
    q=pd.concat(all_p)
    assert q.load_id.is_unique and np.isfinite(q[LOSSES+MARKETS+["risk"]]).all().all()
    old=pd.read_csv(TABLES/"factor_predictions.csv",dtype={"block":str}).query("block=='time'").set_index("load_id")
    for key,col in [("independent","W3G1M0"),("huber","W3G1M1")]:
        np.testing.assert_allclose(q[key],old.loc[q.load_id,col],atol=1e-6)
    export(q,"probe_predictions")
    export(pd.DataFrame(logs),"probe_fits")


if __name__=="__main__":
    run()
