"""Matched direct-price parameterisation, log-offset and objective checks."""
import numpy as np
import pandas as pd
from targets import DIR,lad,loads,splits,base,huber,ridge,export


def check():
    records=[]
    for fold,a,b in splits(loads()):
        for m in (0,1):
            x,z=base(a,b,3,m)
            j=x.columns.get_loc("log2_distance")
            sd=np.log2(a.distance/500).std(ddof=0)
            center=np.log2(a.distance/500).mean()
            offset=np.zeros(x.shape[1])
            offset[0],offset[j]=np.log(500)+np.log(2)*center,np.log(2)*sd
            x,z=x.to_numpy(),z.to_numpy()
            np.testing.assert_allclose(z@offset,np.log(b.distance))
            p=pd.read_csv(DIR/f"time_{fold}_G1_linear_M{m}.csv")
            assert p.load_id.tolist()==b.load_id.tolist()
            h=p[["load_id","group"]].copy()
            d=a.distance.to_numpy()
            r=a.posted_rate.to_numpy()/d
            for k in ["square","absolute","huber"]:
                scale={"square":np.sqrt((d*d).mean()),"absolute":d.mean(),"huber":np.median(d)}[k]
                # Explicit direct-price design: every column, including the constant, interacts with miles.
                xd=x*(d/scale)[:,None]
                y=a.posted_rate.to_numpy()/scale
                gap=0.
                if k=="square":beta=ridge(xd,y)
                if k=="absolute":beta,gap=lad(xd,y,np.ones(len(y)))
                if k=="huber":beta,_=huber(xd,y)
                out=(z*b.distance.to_numpy()[:,None])@beta
                h["DX_"+k]=out
                e=y-xd@beta
                w=d/scale
                np.testing.assert_allclose(e,w*(r-x@beta),atol=1e-10)
                t={"square":"T4","absolute":"T3","huber":"T2"}[k]
                if k=="square":np.testing.assert_allclose(out,p.T4_square,atol=1e-6)
                records.append(dict(fold=fold,market=m,loss=k,scale=scale,relative_gap=gap,
                    mean_abs_DX_difference=abs(out-p[t+"_"+k]).mean(),
                    mean_abs_log_difference=abs(p["T5_"+k]-p["T6_"+k]).mean(),
                    max_abs_log_difference=abs(p["T5_"+k]-p["T6_"+k]).max()))
            h.to_csv(DIR/f"dx_{fold}_G1_linear_M{m}.csv",index=False)
    export(pd.DataFrame(records),"target_identities")


if __name__=="__main__":check()
