"""Figures for the chronological optimisation review."""
from .shortlist import OUT, FLAGS, PAIRS
from plots import plt,TEAL,BLUE,RED,SUB
import pandas as pd
import numpy as np


def main():
    s=pd.read_csv(OUT/"metrics/trial_summary.csv")
    z=pd.read_csv(OUT/"metrics/shortlist_metrics.csv")
    dev=z[z.period=="Development"]
    d=pd.read_pickle(OUT/"predictions/shortlist_dev.pkl.gz")
    labels=dict(original="Original", revised="Revised", log="Tuned log",rpm="Tuned RPM",cat="CatBoost",
                restricted="Restricted Cat",numpy="NumPy")
    label=lambda x:labels.get(x,x)
    def draw(title,y):
        f,a=plt.subplots(figsize=(10,5.2),layout="constrained")
        a.set(title=title,ylabel=y)
        return f,a
    def save(f,key):
        f.savefig(OUT/"figures"/(key+".png"),dpi=220)
        plt.close(f)
    for i,best in enumerate([False,True]):
        f,a=draw("Best development MAE through each trial" if best else "Development MAE across fixed search budgets","Pooled MAE ($)")
        for k,g in s.groupby("study"):
            v=g.mae.reset_index(drop=True)
            a.plot(range(1,len(g)+1),v.cummin() if best else v,".-",label=k)
        a.set_xlabel("Trial within study")
        a.legend()
        save(f,"02_best" if best else "01_history")
    h=s[s.study=="primary"]
    f,axes=plt.subplots(1,3,figsize=(12,4.8),layout="constrained")
    for a,k in zip(axes,["delta","ridge","window"]):
        for name,g in h.groupby("target"):a.scatter(g[k],g.mae,label=name,alpha=.75)
        if k!="window":a.set_xscale("log")
        a.set(xlabel=k,ylabel="Development MAE ($)")
    axes[-1].legend()
    f.suptitle("Huber search across 20 matched pairs")
    save(f,"04_parameters")
    f,a=draw("Log target gain under identical Huber parameters","Mean absolute error improvement ($)")
    g=h.reset_index(drop=True)
    delta=g.mae.iloc[1::2].to_numpy()-g.mae.iloc[::2].to_numpy()
    a.bar(np.arange(1,21),delta,color=np.where(delta>0,TEAL,RED))
    a.set_xlabel("Matched pair · positive values favour log RPM")
    save(f,"03_paired_target_effect")
    for num,key,title,units in [(5,"mae","Development performance","MAE ($)"),(7,"mae","Shipments with market index below one","MAE ($)"),
                                  (9,"median_error","Median signed error","Predicted minus actual ($)")]:
        sub=dev[(dev.group==("index" if num==7 else "all"))&(dev.bucket==("below 1" if num==7 else "all"))].set_index("model")
        f,a=draw(title,units)
        a.bar([label(n) for n in FLAGS],sub.loc[FLAGS,key],color=TEAL)
        a.tick_params(axis="x",rotation=15)
        save(f,f"{num:02d}_{key}")
    f,a=draw("Monthly model stability","MAE ($)")
    sub=z[z.period.eq("Mar-Oct") & z.group.eq("month")]
    if sub.empty:sub=dev[dev.group=="month"]
    for n in ["original","revised","log","cat","restricted"]:
        g=sub[sub.model==n].copy()
        g["month"]=g.bucket.astype(int)
        g=g.sort_values("month")
        a.plot(g.month,g.mae,"o-",label=label(n))
    a.set_xlabel("Month in 2025")
    a.legend(ncol=3)
    save(f,"06_monthly")
    f,a=draw("Central signed errors across development shipments","Cumulative share of shipments")
    for n in ["original","revised","log"]:
        e=np.sort(d[n]-d.posted_rate)
        a.plot(e,np.arange(1,len(e)+1)/len(e),label=label(n))
    a.set(xlim=(-200,200),xlabel="Predicted minus actual ($) · central range")
    a.legend()
    save(f,"08_errors")
    f,a=draw("Ordinary shipments · Pearson correlation of signed errors","")
    ordinary=(d.posted_rate/d.distance).between(1,5)
    cols=["revised","log","rpm","cat","restricted","numpy"]
    r=d.loc[ordinary,cols].sub(d.posted_rate[ordinary],axis=0).corr()
    a.imshow(r,cmap="Blues",vmin=0,vmax=1)
    for i,j in np.ndindex(r.shape):a.text(j,i,f"{r.iloc[i,j]:.2f}",ha="center",va="center",color="white" if r.iloc[i,j]>.7 else "black")
    a.set_xticks(range(6),[label(k) for k in cols],rotation=20)
    a.set_yticks(range(6),[label(k) for k in cols])
    save(f,"10_correlations")
    f,a=draw("Equal-weight ensembles on development loads","Pooled MAE ($)")
    sub=dev[dev.group=="all"].set_index("model")
    keys=["log"]+[x+"+"+y for x,y in PAIRS]
    a.bar([label(k) for k in keys],sub.loc[keys,"mae"],color=TEAL)
    a.set_ylim(85,110)
    save(f,"11_ensembles")
    f,a=draw("Development accuracy at five price tolerances","Shipments within tolerance (%)")
    for k in ["original","revised","log","cat","restricted"]:
        a.plot([1,5,10,15,20],sub.loc[k,["within1","within5","within10","within15","within20"]],"o-",label=label(k))
    a.legend()
    a.set_xlabel("Absolute percentage error threshold (%)")
    save(f,"12_accuracy")
    f,a=draw("Development and retrospective comparisons","MAE ($)")
    sub=z[z.group.eq("all") & z.period.isin(["Development","Sep-Oct"]) & z.model.isin(FLAGS)]
    sub.pivot(index="model",columns="period",values="mae").rename(index=labels).plot.bar(ax=a,rot=15)
    save(f,"13_periods")
    f,a=draw("Compute time and development accuracy","Pooled MAE ($)")
    for k,g in s.groupby("study"):a.scatter(g.seconds,g.mae,label=k,alpha=.7)
    a.set(xscale="log",xlabel="Trial seconds across all three folds (log scale)")
    a.legend()
    save(f,"14_compute")


if __name__=="__main__":main()
