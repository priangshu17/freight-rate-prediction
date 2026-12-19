"""Render the seventeen final evaluation figures from saved holdout ledgers."""
from .final import PRIMARY,DECEMBER,RESULT,destination
from plots import plt,TEAL,BLUE,RED,SUB
import numpy as np
import pandas as pd


def main():
    models=[PRIMARY,DECEMBER]
    data=[pd.read_csv(RESULT/"holdout"/(m+".csv"),parse_dates=["date"]) for m in models]
    metrics=pd.read_csv(RESULT/"metrics/holdout_metrics.csv")
    comp=pd.read_csv(RESULT/"metrics/development_comparison.csv")
    labels=["Primary · indexed log Huber","Restricted · NumPy booster"]
    palette=[TEAL,BLUE]

    def double(title):
        fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
        fig.suptitle(title,fontsize=18,fontweight="bold")
        for ax,label in zip(axes,labels):ax.set_title(label)
        return fig,axes

    def save(fig,name):
        fig.savefig(destination("figures",name+".png"),dpi=240)
        plt.close(fig)

    for number,x,y,title,xlabel,ylabel in [
        (1,"actual_rate","predicted_rate","Observed and predicted freight prices","Actual price ($)","Predicted price ($)"),
        (2,"actual_rpm","predicted_rpm","Observed and predicted unit rates","Actual RPM ($/mile)","Predicted RPM ($/mile)"),
        (5,"predicted_rate","signed_error","Bias across predicted prices","Predicted price ($)","Signed error ($)"),
        (6,"distance","signed_error","Bias across distances","Distance (miles)","Signed error ($)"),
        (7,"cleaned_weight","signed_error","Bias across corrected shipment weights","Cleaned weight (lb)","Signed error ($)"),
        (8,"market_index","signed_error","Bias across observed market conditions","Market index","Signed error ($)")]:
        fig,axes=double(title)
        for ax,d in zip(axes,data):
            for flag,c,label in [(False,TEAL,"Ordinary"),(True,RED,"Extreme")]:
                g=d[d.extreme_price_flag.eq(flag)].dropna(subset=[x,y])
                ax.scatter(g[x],g[y],s=5,alpha=.32,color=c,label=f"{label} · {len(g):,}")
            if number<3:
                limit=max(d[x].max(),d[y].max())
                ax.plot([0,limit],[0,limit],"--",color=SUB,lw=1)
            else:ax.axhline(0,color=SUB,lw=1)
            ax.set(xlabel=xlabel,ylabel=ylabel)
            ax.legend(frameon=False)
        save(fig,f"{number:02d}_{x}_{y}")

    for num,k,title,unit in [(3,"signed_error","Signed residual distribution","Signed error ($)"),
                 (4,"absolute_error","Absolute residual distribution","Absolute error ($)"),
                 (14,"absolute_percentage_error","Relative error distribution","Absolute error (%)")]:
        fig,axes=double(title)
        bounds=np.linspace(min(d[k].min() for d in data),max(d[k].max() for d in data),100)
        for ax,d,c in zip(axes,data,palette):
            ax.hist(d[k],bins=bounds,color=c,log=True,label=f"{len(d):,} loads")
            ax.set(xlabel=unit,ylabel="Loads (log scale)")
            ax.legend(frameon=False)
        save(fig,f"{num:02d}_{k}")

    fig,axes=double("Average posted price by shipment date")
    for ax,d,c in zip(axes,data,palette):
        g=d.groupby("date")[["predicted_rate","actual_rate"]].mean()
        ax.plot(g.index,g.actual_rate,color=SUB,label="Observed")
        ax.plot(g.index,g.predicted_rate,color=c,label="Predicted")
        ax.tick_params(axis="x",rotation=25)
        ax.set(ylabel="Daily mean price ($)",xlabel=f"2025 · {len(d):,} loads")
        ax.legend(frameon=False)
    save(fig,"09_daily")

    for num,key,title in [(10,"month","September and October"),(11,"equipment","Equipment categories"),
            (12,"distance_bucket","Distance groups (miles)"),(13,"extreme_price_flag","Ordinary and extreme unit rates")]:
        g=metrics[metrics.group==key]
        a=g.pivot(index="bucket",columns="model",values="mae")
        order={"month":["September","October"],"distance_bucket":sorted(a.index,key=lambda k:float(k[1:].split(",")[0])) if key=="distance_bucket" else []}.get(key,a.index)
        a=a.loc[order,models]
        fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
        a.set_axis(labels,axis=1).plot.barh(ax=ax,color=palette)
        counts=g[g.model==PRIMARY].set_index("bucket").n
        ax.set_yticklabels([f"{ {'True':'Extreme','False':'Ordinary'}.get(k,k)}  (n={int(counts[k]):,})" for k in a.index])
        ax.set(xlabel="MAE ($ per shipment)",ylabel="",title=title)
        ax.legend(frameon=False)
        save(fig,f"{num:02d}_{key}")

    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    for d,c,label in zip(data,palette,labels):
        v=np.sort(d.absolute_percentage_error)
        ax.plot(v,100*np.arange(1,len(v)+1)/len(v),color=c,label=label)
    ax.set(xlim=(0,40),xlabel="Absolute percentage error threshold (%)",ylabel="Shipments within threshold (%)",title="Accuracy at tolerances up to 40% · 9,523 loads")
    ax.legend(frameon=False)
    save(fig,"15_thresholds")
    for num,title in [(16,"Development and final holdout"),(17,"Final holdout error by model")]:
        fig,axes=double(title)
        for ax,metric in zip(axes,["mae","rmse"]):
            g=comp[comp.metric==metric].set_index("model").loc[models]
            cols=["development","holdout"] if num==16 else ["holdout"]
            g[cols].set_axis(["Primary","Restricted"]).plot.bar(ax=ax,rot=0,color=palette if num==16 else [TEAL])
            ax.set(title=metric.upper()+" ($)",xlabel="Development n=29,222 · holdout n=9,523" if num==16 else "Holdout n=9,523")
        save(fig,f"{num:02d}_comparison")


if __name__=="__main__":main()
