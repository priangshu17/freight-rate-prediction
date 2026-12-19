"""One frozen holdout. The archived OOF ledger is used only for retrospective comparison."""
from .final import *
from .final_metrics import ledger,analyse,measures
from . import OUT


def main():
    data=labelled()
    train=data[data.date<"2025-09-01"]
    test=data[data.date>="2025-09-01"]
    assert (len(train),len(test))==(38477,9523)
    stats=[]
    shares=[]
    changes=[]
    archive=pd.read_csv(OUT/"oof.csv",usecols=["load_id","posted_rate",PRIMARY,DECEMBER])
    assert len(archive)==29222 and archive.load_id.is_unique and set(archive.load_id)<=set(train.load_id)
    for model in CONFIG:
        columns=INPUTS+(COORDS+["market_index"] if model==PRIMARY else [])
        pred=forecast(train,test[columns],model,"holdout")
        d=ledger(train,test,pred)
        d.to_csv(destination("holdout",model+".csv"),index=False)
        stats.extend(analyse(model,d))
        extreme=d[d.extreme_price_flag]
        shares.append(dict(model=model,n=len(extreme),total=len(d),absolute_pct=100*extreme.absolute_error.sum()/d.absolute_error.sum(),
            squared_pct=100*extreme.squared_error.sum()/d.squared_error.sum()))
        e=archive[model]-archive.posted_rate
        old=measures(pd.DataFrame(dict(signed_error=e,actual_rate=archive.posted_rate,absolute_percentage_error=100*abs(e)/archive.posted_rate)))
        for metric,value in measures(d).items():
            base=old[metric]
            changes.append(dict(model=model,metric=metric,development=base,holdout=value,delta=value-base,
                                percent_change=100*(value-base)/abs(base) if base else np.nan))
    pd.DataFrame(changes).to_csv(destination("metrics","development_comparison.csv"),index=False)
    pd.DataFrame(stats).to_csv(destination("metrics","holdout_metrics.csv"),index=False)
    pd.DataFrame(shares).to_csv(destination("error_analysis","extreme_contributions.csv"),index=False)


if __name__=="__main__":main()
