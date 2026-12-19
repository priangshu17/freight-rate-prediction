"""Independent checks against archived trials and forecasts before promoting models."""
import json
from .submission import CAT, OUT, predict
from .final import INPUTS,COORDS,labelled
from .optimise import OUT as STUDY,split,plans
import numpy as np
import pandas as pd


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    config=json.loads((STUDY/"configurations/shortlist.json").read_text())
    cat=config["configs"]["restricted"]
    assert config["keys"]["restricted"]=="restricted_05"
    assert cat==dict(family="cat",target="rpm",loss=CAT["loss_function"],iterations=CAT["iterations"],
        depth=CAT["depth"],lr=CAT["learning_rate"],l2=CAT["l2_leaf_reg"],random_strength=CAT["random_strength"],
        subsample=CAT["subsample"],delta=.1,window=30,power=1.)
    assert config["configs"]["revised"]==dict(family="huber",target="log",delta=.1,ridge=1.,window=30,power=1.)
    assert config["seeds"]["estimator"]==CAT["random_seed"]
    for group in ["primary","restricted","cat"]:
        for i,c in enumerate(plans(group)):
            row=json.loads((STUDY/f"trials/{group}_{i:02}.json").read_text())
            assert row["config"]==c and row["status"]=="complete"
    metrics=pd.read_csv(STUDY/"metrics/shortlist_metrics.csv")
    records=[]
    for period,file in [("Development","dev"),("Sep-Oct","9")]:
        d=pd.read_pickle(STUDY/f"predictions/shortlist_{file}.pkl.gz")
        assert d.index.is_unique
        van=d.equipment.eq("Dry Van")
        band=van & d.distance.between(300,420)
        groups=[("all","all",np.ones(len(d),bool)),("index","below 1",d.market_index<1),
            ("analogue","lane",van & d.pickup.eq("Lexington") & d.delivery.eq("Fort Wayne")),
            ("analogue","band",band),("analogue","weight_band",band & d.weight.abs().between(27000,37000))]
        groups.extend(("month",str(m),d.date.dt.month==m) for m in sorted(d.date.dt.month.unique()))
        for group,bucket,mask in groups:
            g=d.loc[mask]
            row=dict(period=period,group=group,bucket=bucket,n=len(g))
            for model in ["revised","log","restricted","numpy"]:
                error=g[model]-g.posted_rate
                record=metrics[(metrics.period==period)&(metrics.group==group)&(metrics.bucket==bucket)&(metrics.model==model)].iloc[0]
                mae=error.abs().mean()
                np.testing.assert_allclose([mae,np.sqrt((error**2).mean()),error.abs().median(),100*error.abs().sum()/g.posted_rate.sum()],
                                          [record.mae,record.rmse,record.median_ae,record.wape])
                row[model]=mae
            row["dollars_saved"]=(row["numpy"]-row["restricted"])*len(g)
            records.append(row)
    table=pd.DataFrame(records)
    table.to_csv(OUT/"historical_comparison.csv",index=False)
    # Replay one development fold through the new deployment implementation with exact input allowlists.
    train,test=split(labelled(),3)
    h=pd.read_pickle(STUDY/"predictions/shortlist_dev.pkl.gz").loc[test.load_id]
    for name,fields in [("restricted",INPUTS),("revised",INPUTS+COORDS+["market_index"])]:
        values,_=predict(train,test[fields],name=="restricted")
        np.testing.assert_allclose(values,h[name],rtol=1e-10,atol=1e-7)
        print(name,"max replay difference",np.max(abs(values-h[name])))
    print("All 76 trial configurations and completed statuses verified.")


if __name__=="__main__":main()
