"""Build separate 16:9 presentation figures and compact versions for the report."""
from pathlib import Path
import os
from backtest import ROOT, OUT, TABLES, read_loads, SIGNALS
from stability import diagnostics

os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as md
from matplotlib.ticker import StrMethodFormatter
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

INK, SUB, GRID = "#112e43", "#466178", "#d6e2e7"
TEAL, BLUE, RED = "#00776f", "#335fbb", "#bc5027"
COLORS = [SUB, TEAL, RED, BLUE]
LABELS = ["A1  Baseline","A2  Market","A3  Quote","A4  Both"]
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct".split()
plt.rcParams.update({"font.size":11.5,"text.color":INK,"text.parse_math":False,
                     "axes.labelcolor":SUB,"axes.edgecolor":GRID,"axes.axisbelow":True,
                     "axes.spines.top":False,"axes.spines.left":False,"axes.spines.right":False,
                     "xtick.color":SUB,"ytick.color":SUB,"xtick.major.size":0,"ytick.major.size":0,
                     "xtick.major.pad":7,"ytick.major.pad":6,"axes.titleweight":"bold",
                     "axes.titlepad":10,"axes.titlesize":12.5})


def table(name):
    return pd.read_csv(TABLES/(name+".csv"))


def page(title,caption,section="QUOTE STABILITY"):
    f=plt.figure(figsize=(12.8,7.2),dpi=120)
    f.text(.055,.924,"SPOTTER    /    FREIGHT RATES     •     "+section,color=TEAL,weight="bold")
    f.text(.055,.826,title,size=21,weight="bold")
    f.add_artist(Line2D([.055,.95],[.108,.108],transform=f.transFigure,color=GRID))
    f.text(.055,.051,caption,color=SUB,size=10)
    return f


def draw(f,rect=(.095,.215,.852,.485)):
    ax=f.add_axes(rect)
    ax.grid(axis="y",color=GRID,lw=.7)
    return ax


def finish(f,book,name,report=False):
    if report:
        from matplotlib.transforms import Bbox
        # The report supplies its own title and numbered caption.
        f.savefig(ROOT/"report"/"figures"/(name+".png"),dpi=180,
                  bbox_inches=Bbox.from_extents(.38,.87,12.44,5.74))
    f.text(.95,.051,name[:2],ha="right",weight="bold",color=TEAL)
    f.savefig(OUT/"charts"/(name+".png"),dpi=300)
    book.savefig(f,dpi=180)
    plt.close(f)


def correlations(book):
    m=table("quote_periods").iloc[-10:]
    for no,stat,heading in [(23,"spearman","Rank correlation reverses between March and April"),
                            (24,"pearson","Linear correlation also changes sign across months")]:
        f=page(heading,"Each month uses all labelled loads. September and October appear only in descriptive checks.")
        ax=draw(f,(.104,.216,.84,.473))
        for field,label,c in [("rpm","Dollars per mile",TEAL),("posted_rate","Total posted price",BLUE)]:
            ax.plot(MONTHS,m[stat+"_"+field],lw=2.6,ms=7,marker="o",color=c,label=label)
        ax.set(ylim=(-1.1,1.1),ylabel=stat.title()+" correlation with quote")
        ax.axhline(0,color=INK,lw=1)
        ax.legend(loc="lower center",bbox_to_anchor=(.5,1.012),frameon=False,ncol=2)
        finish(f,book,f"{no}_monthly_{stat}")

    f=page("The reversal is visible within weeks",
           "Weekly points use complete Monday to Sunday weeks. Trailing windows contain all loads in the last 28 days, including the end date.")
    ax=draw(f,(.102,.216,.843,.474))
    for file,c,label,lw in [("quote_weekly",BLUE,"Weekly",1.6),("quote_rolling_28d",TEAL,"Trailing 28 days",2.9)]:
        s=table(file)
        if "days" in s:s=s[s.days==7]
        ax.plot(pd.to_datetime(s.end),s.spearman_rpm,label=label,color=c,lw=lw,
                marker="o" if c==BLUE else None,ms=3)
    ax.set(xlim=(pd.Timestamp("2025-01-01"),pd.Timestamp("2025-11-01")-pd.Timedelta(hours=1)),
           ylim=(-1.1,1.1),ylabel="Spearman correlation with $/mile")
    ax.axhline(0,color=INK,lw=1)
    ax.xaxis.set_major_locator(md.MonthLocator())
    ax.xaxis.set_major_formatter(md.DateFormatter("%b"))
    ax.axvspan(pd.Timestamp("2025-09-01"),pd.Timestamp("2025-11-01"),alpha=.55,
               color=GRID,label="Reserved months")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.012),frameon=False,ncol=3)
    finish(f,book,"25_rolling",True)


def relationships(book,d):
    f=page("The quote tracks, reverses or loses the unit price",
           "Axes show detail from 0.5 to 3.8. Monthly rank correlations use all observations, including points outside that range.")
    for j,(month,g) in enumerate(d.groupby("month")):
        r=g.rpm.rank().corr(g.quote_signal.rank())
        c=TEAL if r>.8 else RED if r<-.8 else BLUE
        a=draw(f,(.08+.179*(j%5),.507-.304*(j//5),.153,.206))
        a.scatter(g.quote_signal,g.rpm,s=2.5,alpha=.28,color=c,rasterized=True,lw=0)
        a.set(xlim=(.5,3.8),ylim=(.5,3.8),xticks=[1,2,3],yticks=[1,2,3])
        a.set_title(f"{MONTHS[j]}   ρ {r:+.2f}",color=c,size=11.5,pad=6)
        a.tick_params(labelleft=j%5==0,labelbottom=j>=5,labelsize=9)
        if j%5==0:a.set_ylabel("$/mile",size=10)
    f.text(.51,.128,"Quote signal",ha="center",color=SUB,size=10)
    finish(f,book,"26_monthly_scatter")

    f=page("Which relationship fits each month?",
           "Histograms show the central range. Each bin is a fraction of all loads in the period. The offset 4.15 is a diagnostic hypothesis.")
    for j,(col,title) in enumerate([("direct_gap","Unit price minus quote"),
                                    ("inverse_gap","Unit price plus quote minus 4.15")]):
        a=draw(f,(.094+j*.465,.242,.368,.422))
        for ids,c,label in [([1,2,3,6,9],TEAL,"Jan–Mar, Jun, Sep"),([4,5,7,10],RED,"Apr, May, Jul, Oct"),([8],BLUE,"Aug")]:
            v=d.loc[d.date.dt.month.isin(ids),col]
            a.hist(v,bins=np.arange(-1.01,1.02,.02),histtype="step",
                   weights=np.full(len(v),100/len(v)),lw=2,color=c,label=label)
        a.set_title(title,loc="left")
        a.set(xlim=(-1,1),ylim=(0,38),xlabel="Diagnostic residual")
        if j==0:
            a.set_ylabel("Share per 0.02 bin (%)")
            f.legend(*a.get_legend_handles_labels(),ncol=3,loc="center",bbox_to_anchor=(.51,.763),frameon=False)
    finish(f,book,"27_residuals")

    f=page("The same timing appears across shipment groups",
           "Median of within-group rank correlations. Groups need at least 30 trips in the month. Each eligible group counts once.")
    s=table("subgroup_summary").pivot(index="field",columns="month",values="median")
    s=s.loc[["equipment","band","pickup","delivery"]]
    a=draw(f,(.196,.277,.735,.408))
    a.grid(False)
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list("signed",[RED,"#fafafa",TEAL])
    a.imshow(s,cmap=cmap,vmin=-1,vmax=1,aspect="auto")
    a.set_xticks(range(10),MONTHS)
    a.set_yticks(range(4),["Equipment","500-mile band","Pickup city","Delivery city"])
    for (row,col),v in np.ndenumerate(s.values):
        a.text(col,row,f"{v:+.2f}",ha="center",va="center",color="white" if abs(v)>.55 else INK,weight="bold",size=11)
    a.set_title("Median Spearman correlation of quote and price per mile",loc="left")
    f.text(.20,.163,"Negative",color=RED,weight="bold")
    f.text(.31,.163,"Near zero",color=SUB,weight="bold")
    f.text(.43,.163,"Positive",color=TEAL,weight="bold")
    finish(f,book,"28_subgroups")

def ablations(book):
    metrics = table("metrics")
    monthly = metrics.query("level=='month'").pivot(index="period",columns="variant",values="mae")
    f=page("April erased the quote’s March advantage",
           "Mean absolute error in dollars per load. Each pair of months uses one frozen fit. All models scored the same 29,222 shipments.",
           "FEATURE ABLATION")
    a=draw(f,(.087,.214,.866,.455))
    for j,variant in enumerate(SIGNALS):
        bars=a.bar(np.arange(6)+(j-1.5)*.198,monthly[variant],color=COLORS[j],label=LABELS[j],width=.18)
        a.bar_label(bars,fmt="%.0f",padding=3,size=9.5)
    for x in [1.5,3.5]:a.axvline(x,ls="--",color=GRID)
    a.set(xticks=np.arange(6),xticklabels=MONTHS[2:8],ylim=(0,370),xlim=(-.49,5.49),ylabel="MAE ($)")
    a.legend(loc="lower center",bbox_to_anchor=(.5,1.04),frameon=False,ncol=4)
    finish(f,book,"29_monthly_mae",True)

    t=table("ablation")
    f=page("Market alone has the lowest average and worst-month errors",
           "Lower is better. MAE pools individual loads. Worst month is the maximum of the six monthly MAEs for each model.",
           "FEATURE ABLATION")
    for i,(field,label) in enumerate([("mae","Pooled MAE ($)"),("worst_mae","Worst monthly MAE ($)")]):
        a=draw(f,(.177+.436*i,.21,.31,.48))
        a.grid(False)
        a.grid(axis="x",color=GRID)
        bars=a.barh(range(4),t[field],color=COLORS,height=.6)
        a.bar_label(bars,labels=[f"${v:.2f}" for v in t[field]],padding=5,weight="bold",size=11)
        a.set(xlim=(0,430),yticks=range(4),yticklabels=LABELS if i==0 else [""]*4)
        a.invert_yaxis()
        a.set_title(label,loc="left")
    finish(f,book,"30_ablation")


def render():
    (OUT/"charts").mkdir(exist_ok=True,parents=True)
    with PdfPages(OUT/"signal_charts.pdf") as book:
        correlations(book)
        relationships(book,diagnostics(read_loads()))
        ablations(book)


if __name__ == "__main__":
    render()
