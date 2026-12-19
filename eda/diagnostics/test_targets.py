"""Tests for split search, leaf updates, target inversion and saved scores."""
import numpy as np
import pandas as pd
from target_tree import encode,partition,location,boost,MIN_LEAF
from targets import DIR,TABLES,export
from target_stats import data


def tree_checks():
    rng=np.random.default_rng(2025)
    x=np.c_[rng.normal(size=613),rng.integers(2,size=613),rng.integers(7,size=613)]
    z=x[:32].copy()
    encoded=encode(x,z)
    for loss in ["square","absolute","huber"]:
        y=x[:,0]+2*x[:,1]+.4*x[:,2]
        w=rng.uniform(.1,2,len(x)) if loss!="huber" else np.ones(len(x))
        shift=location(y,w,loss)
        r=y-shift
        grad=w*{"square":r,"absolute":np.sign(r),"huber":r.clip(-.1,.1)}[loss]
        if loss=="absolute":
            assert max(sum(w[r<0]),sum(w[r>0]))<=w.sum()/2
        if loss=="huber":assert abs(grad.mean())<1e-6
        if loss=="square":assert abs(grad.sum())<1e-8
        nodes,other=partition(encoded,w,grad)
        np.testing.assert_array_equal(nodes[:len(z)],other)
        # Exhaustive search across the same binned cuts at each level.
        for level in range(3):
            parent=nodes>>(3-level)
            for node in np.unique(parent):
                ix=parent==node
                scores=[]
                for u in encoded[0]:
                    for cut in np.unique(u):
                        right=ix&(u>cut)
                        left=ix&~right
                        if min(right.sum(),left.sum())>=MIN_LEAF:
                            scores.append(sum(grad[p].sum()**2/w[p].sum() for p in [left,right]))
                right=ix&((nodes>>(2-level))%2==1)
                if scores:
                    np.testing.assert_allclose(max(scores),sum(grad[p].sum()**2/w[p].sum() for p in [right,ix&~right]))
                else:assert not right.any()
        pred=boost(encoded,y,w,loss)
        assert np.mean(abs(pred-y[:len(z)]))<np.mean(abs(y[:len(z)]-shift))
        z[1:]+=100
        assert np.isclose(boost(encode(x,z),y,w,loss)[0],pred[0])
        z=x[:32].copy()
    print("Tree checks passed")


def verify():
    d=data().set_index("load_id")
    def tab(key):return pd.read_csv(TABLES/f"target_{key}.csv")
    fits=pd.concat([pd.read_csv(p) for p in DIR.glob("*_fit.csv")],ignore_index=True)
    assert fits.gap.max()<1e-5
    export(fits,"target_fits")
    for (g,fam),s in tab("summary").groupby(["geo","family"]):
        p=tab(f"G{g}_{fam}").set_index("load_id")
        assert p.index.equals(d[d.month>=3].index) and p.index.is_unique
        np.testing.assert_allclose(p.posted_rate,d.loc[p.index,"posted_rate"])
        for row in s.itertuples():
            col=row.model+"_"+row.market
            if row.market=="M2":np.testing.assert_allclose(p[col],(p[row.model+"_M0"]+p[row.model+"_M1"])/2)
            e=p[col]-p.posted_rate
            np.testing.assert_allclose([e.abs().mean(),np.linalg.norm(e)/np.sqrt(len(e)),e.abs().median(),
               100*e.abs().sum()/p.posted_rate.sum(),e.mean(),e.median(),1-e.var(ddof=0)/p.posted_rate.var(ddof=0)
                -e.mean()**2/p.posted_rate.var(ddof=0)],
               [row.mae,row.rmse,row.medae,row.wape,row.bias,row.median_error,row.r2],atol=1e-7)
        if g==1:
            for row in fits.query("tag=='time' and geo==1 and family==@fam and smear==smear").itertuples():
                h=p[p.fold==row.fold]
                k=row.model
                assert pd.to_datetime(h.date).dt.month.min()==row.cal_month+1
                np.testing.assert_allclose(h[f"{k}_M{row.market}"]*row.smear,h[f"{k}_smear_M{row.market}"])
    assert len(tab("transfer").query("fold=='pooled'"))==16*2*3*3
    print("Identity, retransformation and all pooled metric checks passed")


if __name__=="__main__":
    tree_checks()
    verify()
