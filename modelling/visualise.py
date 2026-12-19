"""Fourteen standalone slide figures plus selected panels for the report."""
from . import OUT,ROOT
from .data import evaluation_data
import numpy as np
import pandas as pd
from plots import draw,plt,PdfPages,RED,BLUE,TEAL,SUB,GRID,MONTHS,INK
from plot_probes import slide,pair
from matplotlib.transforms import Bbox

CHARTS=OUT/"charts"
CHARTS.mkdir(exist_ok=True)
BASE="linear_log_huber_1"
LOG="linear_log_huber_135"
RPM="linear_rpm_huber_135"
HIST="linear_log_huber_14"
CAT="cat_rpm_square_1"
NP="numpy_rpm_square_1"
FAMILY=["cat","linear","numpy","hist","xgb","lgb","extra"]
NAMES=["CatBoost","Additive","NumPy booster","Histogram","XGBoost","LightGBM","Extra Trees"]
KEYS=[k+"_rpm_square_1" for k in FAMILY]
COL=[TEAL,BLUE,RED,"#794b90","#987020",SUB,"#61a3af"]


def read(k):
    return pd.read_csv(OUT/(k+".csv"))


def new(title,note):
    return slide(title,note,"MODEL DEVELOPMENT")


def finish(f,book,k,report=False):
    if report:
        f.savefig(ROOT/"report"/"figures"/(k+".png"),dpi=180,bbox_inches=Bbox.from_extents(.25,.88,12.52,5.74))
    f.text(.95,.051,k[:2],ha="right",weight="bold",color=TEAL)
    f.savefig(CHARTS/(k+".png"),dpi=300)
    book.savefig(f,dpi=180)
    plt.close(f)


def comparisons(book,s):
    for metric,k in [("mae","66_family"),("rmse","67_rmse")]:
        f=new("Common squared RPM objective   /   "+metric.upper(),
              "G3 and W3, one-hot categories and all 29,222 chronological loads. No robust objectives in this comparison. Lower is better.")
        ax=draw(f,(.205,.223,.706,.54))
        for i,(m,c,label) in enumerate([("M0",BLUE,"No index"),("M1",TEAL,"Index"),("M2",RED,"Equal blend")]):
            ax.scatter(s[metric].unstack().loc[KEYS,m],np.arange(7)+(i-1)*.17,c=c,s=50,label=label)
        ax.set_yticks(range(7),NAMES)
        ax.set_ylim(6.6,-1.6)
        ax.set_xlabel(metric.upper()+" ($ per load)")
        ax.legend(ncol=3,frameon=False,loc="upper center")
        finish(f,book,k,k.startswith("66"))
    f=new("The no-index history model loses ground in August",
          "Each panel compares models under the same input availability. History uses only earlier dates and freezes at the forecast origin.")
    t=read("scores").query("scope=='month'")
    for ax,market,lines in zip(pair(f),["M1","M0"],[[(LOG,"Interactions"),(BASE,"Reference"),(CAT,"CatBoost")],
                                       [(HIST,"History"),(NP,"NumPy"),(CAT,"CatBoost")]]):
        for (model,label),color in zip(lines,COL):
            z=t[(t.model==model)&(t.market==market)]
            ax.plot(range(6),z.mae,"o-",color=color,label=label,lw=2.2)
        ax.set_xticks(range(6),MONTHS[2:8])
        ax.set_title("Market index supplied" if market=="M1" else "Restricted inputs")
        ax.set_ylim(60,255 if market=="M0" else 175)
        ax.legend(ncol=3,frameon=False,loc="upper center",fontsize=9,columnspacing=.9,handlelength=1.3)
    f.axes[0].set_ylabel("MAE ($ per load)")
    finish(f,book,"68_monthly",True)
    f=new("History helps the additive model only without the index",
       "Change in MAE from weekday + G3, with each family’s own reference. Each row adds the indicated blocks to that reference.")
    for ax,prefix,title in zip(pair(f),["linear_log_huber_","cat_rpm_square_"],["Log RPM · additive Huber","RPM · CatBoost squared"]):
        x=s.mae.unstack()
        for i,(m,color,name) in enumerate([("M0",BLUE,"No index"),("M1",TEAL,"Index")]):
            val=x.loc[[prefix+j for j in ["12","123","1234","12345","14"]],m]-x.loc[prefix+"1",m]
            ax.scatter(val,np.arange(5)+i*.15,c=color,label=name,s=58)
        ax.axvline(0,ls="--",color=SUB,lw=1)
        ax.set_title(title)
        ax.set_yticks(range(5),["F2","F2+3","F2+3+4","F2+3+4+5","F4 only"],fontsize=10)
        ax.set_ylim(4.6,-1.2)
        ax.set_xlabel("Change in MAE ($)")
        ax.legend(frameon=False,ncol=2,loc="upper center",fontsize=10)
    finish(f,book,"69_features",True)
    f=new("The lower-index subset favours a different tradeoff",
        "Index below 1 is a retrospective reporting group. M2 averages M0 and M1 dollar estimates. No switch is fitted.")
    for ax,metric,title in zip(pair(f),["mae","low"],["All 29,222 loads","4,096 loads below index 1"]):
        for j,(k,name) in enumerate([(LOG,"Log + interactions"),(HIST,"Log + history"),(CAT,"CatBoost")]):
            ax.plot(range(3),s[metric].unstack().loc[k,["M0","M1","M2"]],"o-",color=COL[j],label=name,lw=2)
        ax.set_title(title)
        ax.set_xticks(range(3),["No index","Index","Equal blend"])
        ax.set_ylim(70,180)
        ax.set_xlim(-.18,2.18)
    f.axes[0].set_ylabel("MAE ($)")
    f.axes[0].legend(loc="lower left",fontsize=9,frameon=False)
    finish(f,book,"70_market")


def residuals(book,h):
    p=read("oof").set_index("load_id").loc[h.index]
    v=p[LOG+"_M1"].to_numpy()
    y=h.posted_rate.to_numpy()
    err=v-y
    mask=h.extreme.to_numpy()
    f=new("Most errors lie near the diagonal, with two distant tails",
        "Indexed additive log RPM with interactions. Every shipment is shown. Orange marks unit rates outside $1–5.")
    a=draw(f)
    for i,c in [(~mask,TEAL),(mask,RED)]:a.scatter(v[i],y[i],s=8,alpha=.16 if c==TEAL else .7,c=c,rasterized=True)
    a.plot([0,v.max()],[0,v.max()],ls="--",color=SUB)
    a.set(xlabel="Predicted price ($)",ylabel="Observed price ($)")
    finish(f,book,"71_actual")
    f=new("The centre of the error distribution sits below zero",
          "Signed error equals predicted minus observed price. The central panel range limits the display only. All loads enter the score.")
    a,b=pair(f)
    for ax,vals,title in [(a,err,"All loads"),(b,err[abs(err)<=250],"Within $250 of observed price")]:
        ax.hist(vals,bins=90,color=TEAL,log=ax==a)
        ax.set_title(title)
        ax.axvline(0,color=RED,lw=1.3,ls="--")
        ax.set_xlabel("Signed error ($)")
    a.yaxis.set_major_formatter("{x:,.0f}")
    a.set_ylabel("Loads · log scale")
    finish(f,book,"72_residuals")
    for x,axis,title,k in [(h.distance,"Distance (miles)","Dollar errors widen with mileage","73_distance"),
                         (h.market_index,"Market index","Index levels and signed errors","74_index")]:
        f=new(title,"Indexed log RPM with interactions. Right shows the median and the middle 80% in 20 equal-count bins. Missing index values have no x position." if k=="74_index" else
              "Indexed log RPM with interactions. Right shows the median and middle 80% in 20 equal-count bins. Negative values indicate underprediction.")
        a,b=pair(f)
        for i,c in [(~mask,TEAL),(mask,RED)]:a.scatter(x.to_numpy()[i],err[i],s=5,alpha=.17 if c==TEAL else .7,c=c,rasterized=True)
        z=pd.DataFrame(dict(x=x,e=err)).dropna()
        g=z.groupby(pd.qcut(z.x,20),observed=True)
        b.fill_between(g.x.mean(),g.e.quantile(.1),g.e.quantile(.9),color="#c0e2dc")
        b.plot(g.x.mean(),g.e.median(),color=TEAL,lw=2.4)
        for ax in (a,b):
            ax.set_xlabel(axis)
            ax.axhline(0,color=SUB,lw=1,ls="--")
        a.set_ylabel("Signed error ($)")
        a.set_title("Individual loads")
        b.set_title("Conditional errors ($)")
        finish(f,book,k)

def diagnostics(book,s):
    f=new("Unseen cities and new routes need separate tests",
          "16-city partitions, seed 2025, March–June only. Route masking covers March–August. Roles overlap across partitions.")
    z=read("spatial")
    for ax,m in zip(pair(f),["M1","M0"]):
        a=z[z.fold.isin(["F1+F2","pooled"]) & (z.market==m)].pivot(index="role",columns="model",values="mae")
        for i,(key,name) in enumerate([(LOG,"Interactions"),(CAT,"CatBoost"),(HIST,"History")]):
            ax.scatter(range(4),a.loc[["pickup","delivery","both","new_route"],key],color=COL[i],label=name,s=55)
        ax.set_xticks(range(4),["Pickup","Delivery","Both","Route"])
        ax.set_ylim(75,310)
        ax.set_xlim(-.4,3.4)
        ax.set_title("With index" if m=="M1" else "No index")
        ax.legend(frameon=False,ncol=3,fontsize=9,columnspacing=.6,handletextpad=.15)
    f.axes[0].set_ylabel("MAE ($)")
    finish(f,book,"75_transfer")
    rows=[(LOG,"M1"),(RPM,"M1"),(CAT,"M1"),(CAT,"M0"),(HIST,"M0"),(NP,"M0")]
    labels=["Log M1","RPM M1","Cat M1","Cat M0","History M0","NumPy M0"]
    f=new("Extreme loads remain difficult for every family",
          "Log and RPM use Huber with interactions. Each panel has its own dollar scale. Extreme loads fall outside $1–5 per mile.")
    for ax,key,title in zip(pair(f),["ordinary","extreme"],["28,843 ordinary loads","379 extreme loads"]):
        ax.scatter(s.loc[rows,key],range(6),color=COL[:6],s=66)
        ax.set_yticks(range(6),labels,fontsize=10)
        ax.invert_yaxis()
        ax.set_xlabel("MAE ($)")
        ax.set_title(title)
    finish(f,book,"76_tails")
    f=new("The two additive interaction models make similar errors",
          "Pearson correlation of signed errors on ordinary loads. Excluding extreme prices here reduces the influence of shared tail errors.")
    keys=[k+"_"+m for k,m in rows]
    r=read("corr_ordinary").set_index("model").loc[keys,keys].values
    ax=f.add_axes([.245,.205,.54,.55])
    ax.imshow(r,cmap="BuGn",vmin=.6,vmax=1,aspect="auto")
    for i,j in np.ndindex(r.shape):
        ax.text(j,i,f"{r[i,j]:.3f}",color="white" if r[i,j]>.865 else INK,ha="center",va="center")
    ax.set_xticks(range(6),labels,fontsize=10)
    ax.set_yticks(range(6),labels)
    ax.tick_params(length=0,pad=9)
    finish(f,book,"77_correlations")
    f=new("Training cost varies by orders of magnitude",
          "Median seconds across three folds, one CPU thread, indexed squared RPM. NumPy includes prediction. Feature construction excluded.")
    a=draw(f)
    times=read("fits").query("stage=='A' and market=='M1'").groupby("model").seconds.median()
    a.set_xscale("log")
    a.set_xticks([.02,.05,.1,.2,.5,1,2,5,10,20],["0.02","0.05","0.1","0.2","0.5","1","2","5","10","20"])
    for i,k in enumerate(KEYS):
        x,y=times[k],s.loc[(k,"M1"),"mae"]
        a.scatter(x,y,color=COL[i],s=70)
        a.annotate(NAMES[i],(x,y),xytext=(8,6 if i!=3 else -15),textcoords="offset points",color=INK)
    a.set(xlim=(.014,30),ylim=(111,135),xlabel="Seconds per fit · logarithmic scale",ylabel="MAE ($)")
    finish(f,book,"78_cost")
    f=new("Mileage and equipment matter most to the additive fit",
          "Increase in MAE after shuffling encoded blocks within each fold. Five repeats. The conversion back to dollars uses actual mileage.")
    a=draw(f,(.195,.215,.715,.56))
    z=read("importance")
    z=z[z.model==LOG+"_M1"].sort_values("mean")
    a.barh(z.block,z["mean"],color=TEAL,height=.58)
    for i,x in enumerate(z["mean"]):a.text(x+3,i,f"{x:.1f}",va="center",color=INK)
    a.set(xlim=(0,300),xlabel="Mean increase in MAE ($)")
    finish(f,book,"79_importance")


if __name__=="__main__":
    s=read("summary").set_index(["model","market"])
    with PdfPages(OUT/"model_development_charts.pdf") as book:
        comparisons(book,s)
        residuals(book,evaluation_data())
        diagnostics(book,s)
