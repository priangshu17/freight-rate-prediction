"""Target engineering charts. Standalone video figures and compact report panels."""
from plots import draw,finish,table,OUT,plt,PdfPages,RED,BLUE,TEAL,SUB,GRID,MONTHS,INK
from plot_probes import slide,pair
from target_stats import data
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

T=["T1","T2","T5","T6"]
NAMES=["Price ($)","RPM ($/mi)","ln price","ln RPM"]
COLORS=[BLUE,TEAL,RED,"#72519c"]
LABELS=["Price","RPM","Log price","Log RPM"]
MODELS=["T1_huber","DX_huber","T2_square","T2_absolute","T2_huber","T3_absolute","T4_square","T5_huber","T6_huber"]
SHORT=["Price · Huber","Price · interactions","RPM · squared","RPM · absolute","RPM · Huber","Weighted L1","Weighted L2","Log price · Huber","Log RPM · Huber"]
S=table("target_summary")
TIME=table("target_scores")
M=S.query("geo==1 and market=='M1' and family=='linear'").set_index("model")
CM=LinearSegmentedColormap.from_list("mae",["#006c65","#d0e8e3","#f4f4ee","#edc5b0","#b04420"])


def new(title,caption):
    return slide(title,caption,"TARGET FORMULATION")


def panels(f):
    return [draw(f,(x,y,.372,.202)) for y in [.515,.203] for x in [.10,.58]]


def description(book,d):
    for scatter in [False,True]:
        f=new("Unit rates still change with trip length" if scatter else "Four views of the same 38,477 historical prices",
            "January–August. Orange points mark RPM outside $1–5. Each panel uses a different vertical scale." if scatter else
            "January–August. Counts use a log axis to show sparse tails. T3 and T4 change the training weights while retaining RPM.")
        for ax,t,title,c in zip(panels(f),T,NAMES,COLORS):
            ax.tick_params(labelsize=10)
            if scatter:
                for flag,color in [(False,TEAL),(True,RED)]:
                    r=d[d.extreme==flag]
                    ax.scatter(r.distance,r[t],s=2,alpha=.60 if flag else .12,c=color,rasterized=True)
                ax.set_ylabel(title,fontsize=10)
                if t in T[2:]:ax.set_xlabel("Recorded miles",fontsize=10)
            else:
                ax.hist(d[t],bins=90,log=True,color=c)
                ax.yaxis.set_major_formatter("{x:,.0f}")
                ax.set_title(title,loc="left",fontsize=11,pad=3)
        finish(f,book,"53_distance" if scatter else "52_distributions")
    f=new("Log RPM has the smallest spread in variance across distances",
          "Variance within each mileage band divided by the smallest band variance for that target. Each line starts from its own scale.")
    ax=draw(f,(.116,.235,.827,.525))
    for t,c,title in zip(T,COLORS,LABELS):
        a=d.groupby(pd.cut(d.distance,[0,250,500,1000,1500,2000,np.inf]),observed=True)[t].var()
        ax.plot(range(6),a/a.min(),"o-",c=c,lw=2.5,label=title)
    ax.set_xticks(range(6),["≤250","250–500","500–1k","1k–1.5k","1.5k–2k",">2k"])
    ax.set_yscale("log")
    ax.set_yticks([1,2,4,8,16,32],["1×","2×","4×","8×","16×","32×"])
    ax.set(xlabel="Distance (miles)",ylabel="Relative variance  ·  log scale")
    ax.legend(frameon=False,ncol=2)
    finish(f,book,"54_variance",True)
    f=new("Symmetry can hide heavy tails","Skewness measures asymmetry. Excess kurtosis is zero for a Gaussian distribution. The statistics include every January–August load.")
    a=table("target_stats").query("group=='all' and scope=='all'").set_index("target").loc[T]
    for ax,k,title in zip(pair(f),["skew","excess"],["Skewness","Excess kurtosis"]):
        bars=ax.bar(range(4),a[k],color=COLORS,width=.62)
        ax.set_xticks(range(4),LABELS,fontsize=10)
        ax.bar_label(bars,fmt="%.2f",padding=4)
        ax.set_title(title)
        ax.set_ylim(-a[k].max()*.17,a[k].max()*1.18)
        ax.axhline(0,c=SUB,lw=1)
    finish(f,book,"55_shape")


def models(book):
    f=new("The preferred loss changes with the model family",
          "Mean absolute error in dollars on identical March–August loads. W3 + G1 with market index. Darker teal indicates lower error.")
    for ax,fam in zip(pair(f),["linear","tree"]):
        z=S.query("geo==1 and market=='M1' and family==@fam").set_index("model")
        arr=np.array([[z.loc[t+"_"+k,"mae"] for k in ["square","absolute","huber"]] for t in T])
        ax.imshow(arr,cmap=CM,vmin=100,vmax=155,aspect="auto")
        ax.grid(False)
        ax.set_xticks(range(3),["Squared","Absolute","Huber"])
        ax.set_yticks(range(4),LABELS,fontsize=10)
        ax.set_title("Additive regression" if fam=="linear" else "Boosted trees")
        for (i,j),v in np.ndenumerate(arr):
            ax.text(j,i,f"{v:.2f}",color="white" if v<108 or v>147 else INK,ha="center",va="center",weight="bold")
    finish(f,book,"56_losses",True)
    for k,n in [("mae","57_mae"),("rmse","58_rmse")]:
        f=new("Chronological "+k.upper()+" by objective and market availability",
              "Additive regression with W3 + G1. The interaction design multiplies each predictor by miles. Lower is better.")
        ax=draw(f,(.24,.222,.695,.55))
        for j,c,title in zip(range(3),[BLUE,TEAL,RED],["M0   Independent","M1   Index","M2   Equal blend"]):
            v=S[(S.geo==1)&(S.family=="linear")&(S.market=="M"+str(j))].set_index("model").loc[MODELS,k]
            ax.scatter(v,np.arange(len(v))+.17*(j-1),s=38,c=c,label=title)
        ax.set_yticks(range(len(v)),SHORT)
        ax.set_ylim(len(v)-.45,-1.65)
        ax.legend(loc="upper center",frameon=False,ncol=3,fontsize=10)
        ax.set_xlabel(k.upper()+" ($ per shipment)")
        finish(f,book,n)
    f=new("Month-to-month changes dwarf the gap between robust targets",
          "Market-inclusive models. Left shows monthly MAE. Right isolates the difference between the two additive Huber targets.")
    a,b=pair(f)
    z=TIME.query("geo==1 and family=='linear' and group=='month' and market=='M1'").pivot(index="bucket",columns="model",values="mae")
    for k,c,name in [("T2_huber",TEAL,"RPM"),("T6_huber",RED,"Log RPM"),("T1_huber",BLUE,"Price")]:
        a.plot(range(6),z[k],"o-",color=c,label=name)
    a.legend(frameon=False,ncol=3,fontsize=9)
    a.set_ylabel("MAE ($)")
    a.set_ylim(top=z.T1_huber.max()*1.16)
    diff=z.T6_huber-z.T2_huber
    b.bar(range(6),diff,color=np.where(diff<0,TEAL,RED))
    b.axhline(0,color=SUB,lw=1)
    b.set_ylabel("Log RPM minus RPM ($)")
    for ax in (a,b):ax.set_xticks(range(6),MONTHS[2:8])
    finish(f,book,"59_months",True)

def remaining(book,d):
    p=table("target_G1_linear")
    h=d.set_index("load_id").loc[p.load_id]
    y=p.posted_rate.to_numpy()
    for kind,title,name in [("fitted","Signed errors against estimated price","60_residual_fitted"),
                            ("distance","Longer trips amplify unit-rate errors","61_residual_distance"),
                            ("actual","The largest errors lie far from the diagonal","62_actual")]:
        f=new(title,"G1 with the market index. Both panels retain every load. Orange marks RPM outside $1–5. Residuals equal predicted minus actual.")
        a,b=pair(f)
        for ax,k,tag in zip([a,b],["T2_huber_M1","T6_huber_M1"],["RPM · Huber","Log RPM · Huber"]):
            v=p[k].to_numpy()
            u=h.distance.to_numpy() if kind=="distance" else v
            r=y if kind=="actual" else v-y
            for flag,c in [(False,TEAL),(True,RED)]:
                i=h.extreme.to_numpy()==flag
                ax.scatter(u[i],r[i],s=6,alpha=.8 if flag else .15,c=c,rasterized=True)
            if kind=="actual":ax.plot([0,v.max()],[0,v.max()],ls="--",c=SUB)
            else:ax.axhline(0,c=SUB,lw=1)
            ax.set_title(tag)
            ax.set_xlabel("Distance (miles)" if kind=="distance" else "Predicted price ($)")
        a.set_ylabel("Observed price ($)" if kind=="actual" else "Signed error ($)")
        b.set_ylim(a.get_ylim())
        finish(f,book,name)
    f=new("August changes the low-index ranking",
          "Saved RPM Huber estimates only. Each group removes one month from the low-index scores. May and June have no such observations.")
    ax=draw(f,(.098,.23,.84,.525))
    a=table("target_influence").query("scope=='below'")
    for j,c,name in zip(range(3),[BLUE,TEAL,RED],["M0   Independent","M1   Index","M2   Equal blend"]):
        ax.scatter(np.arange(7)+(j-1)*.15,a["M"+str(j)],s=72,color=c,label=name)
    ax.set_xticks(range(7),["Full set"]+["No "+m for m in MONTHS[2:8]])
    ax.axvline(5.5,c=SUB,ls="--")
    ax.set(ylabel="MAE below index 1 ($)",ylim=(80,122))
    ax.legend(loc="upper center",frameon=False,ncol=3)
    finish(f,book,"63_market",True)
    f=new("The tail remains costly under every target",
          "Additive market models with G1. Horizontal scales differ. Each panel shows MAE on the original price scale.")
    for i,(ax,col,title) in enumerate(zip([draw(f,(.25,.24,.28,.455)),draw(f,(.637,.24,.28,.455))],
                                           ["ordinary","extreme"],["Ordinary   ·   28,843","Extreme   ·   379"])):
        vals=M.loc[MODELS,col]
        ax.scatter(vals,range(len(vals)),s=45,c=RED if i else TEAL)
        ax.set_yticks(range(len(vals)),SHORT if not i else [""]*len(vals))
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("MAE ($)")
    finish(f,book,"64_tail")
    f=new("Spatial features narrow the gap between RPM and log RPM",
          "Market-inclusive additive fits. Each segment spans five city partitions. Dots mark the original 16-city holdout, seed 2025.")
    r=table("target_transfer").query("market=='M1' and size>0 and fold=='pooled'")
    for ax,g in zip(pair(f),[1,3]):
        for i,(model,c,label_) in enumerate([("linear-T2_huber",TEAL,"RPM"),("linear-T6_huber",RED,"Log RPM")]):
            sub=r[(r.geo==g)&(r.model==model)]
            for j,role in enumerate(["pickup","delivery","both"]):
                z=sub[sub.role==role]
                x=j+(i-.5)*.2
                ax.vlines(x,z.mae.min(),z.mae.max(),color=c,lw=3)
                ax.scatter(x,z[(z["size"]==16)&(z.seed==2025)].mae.item(),c=c,s=65,label=label_ if j==0 else None)
        ax.set_xticks(range(3),["Pickup","Delivery","Both"])
        ax.set_title("G1 · Names and mileage" if g==1 else "G3 · Spatial features")
        ax.set(ylim=(98,134),xlim=(-.5,2.5),xlabel="Unseen endpoint")
        ax.legend(frameon=False,loc="upper left",fontsize=10)
    f.axes[0].set_ylabel("MAE ($ per shipment)")
    finish(f,book,"65_transfer",True)


if __name__=="__main__":
    d=data()
    with PdfPages(OUT/"target_formulation_charts.pdf") as book:
        description(book,d)
        models(book)
        remaining(book,d)
