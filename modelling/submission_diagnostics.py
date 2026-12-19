"""Compare two completed submission runs and summarise predictions by shipment group."""
from .submission import OUT, DATA, ROOT, labelled, write_json
import numpy as np
import pandas as pd
import shutil


def main():
    runs=sorted(p.parent for p in OUT.glob("*/metadata.json"))
    previous,current=runs[-2:]
    rows=[]
    for file in ["validation_predictions.csv","december_chart_inputs.csv"]:
        first=pd.read_csv(previous/file)
        second=pd.read_csv(current/file)
        pd.testing.assert_frame_equal(first,second,check_exact=True)
        official=pd.read_csv((ROOT if file.startswith("validation") else DATA)/file)
        pd.testing.assert_frame_equal(second,official,check_exact=True)
        rows.append(dict(file=file,n=len(second),max_abs_difference=abs(first.predicted_rate-second.predicted_rate).max()))
    pd.DataFrame(rows).to_csv(current/"reproducibility.csv",index=False)
    train=labelled()
    old=previous/"before_replacement"
    val=pd.read_csv(DATA/"validation.csv",parse_dates=["date"]).merge(pd.read_csv(current/"validation_predictions.csv"),validate="one_to_one")
    val=val.merge(pd.read_csv(old/"validation_predictions.csv").rename(columns={"predicted_rate":"previous"}),on="load_id",validate="one_to_one")
    known=set(train.pickup)|set(train.delivery)
    groups=[("all",val),("unseen endpoint",val[~(val.pickup.isin(known)&val.delivery.isin(known))]),
            ("missing index",val[val.market_index.isna()]),("negative weight",val[val.weight<0]),("missing weight",val[val.weight.isna()])]
    groups+=list(val.groupby("equipment"))+list(val.groupby(val.date.dt.month_name()))
    stats=[]
    for name,d in groups:
        for unit,v in [("price",d.predicted_rate),("rpm",d.predicted_rate/d.distance),("price_change",d.predicted_rate-d.previous)]:
            stats.append(dict(group=name,unit=unit,n=len(d),minimum=v.min(),maximum=v.max(),mean=v.mean(),sd=v.std(ddof=0),
                **{f"p{q}":v.quantile(q/100) for q in [1,5,25,50,75,95,99]}))
    pd.DataFrame(stats).to_csv(current/"distributions.csv",index=False)
    chart=pd.read_csv(current/"december_chart_inputs.csv")
    prior=pd.read_csv(old/"december_chart_inputs.csv")
    chart=chart.merge(prior[["date","predicted_rate"]].rename(columns={"predicted_rate":"previous"}),on="date",validate="one_to_one")
    chart["change"]=chart.predicted_rate-chart.previous
    chart.to_csv(current/"december_comparison.csv",index=False)
    write_json(OUT/"latest.json",dict(current=current.name,first=previous.name,backup=str(old.relative_to(ROOT))))
    print(current)


if __name__=="__main__":main()
