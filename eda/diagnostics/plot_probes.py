"""Presentation figures and compact report panels for the three diagnostic studies."""
import numpy as np
import pandas as pd
from plots import page,draw,finish,table,OUT,ROOT,plt,PdfPages,RED,BLUE,TEAL,SUB,GRID,MONTHS
from factorial import loads
from tails import label,ledger


def slide(title,caption,section="MARKET INDEX"):
    f=page(title,caption,section)
    f.texts[0].set_text("SPOTTER    /    FREIGHT RATES     •     "+section)
    return f


def pair(f):
    return [draw(f,(x,.237,.363,.45)) for x in (.097,.58)]


def factorial(book):
    a=table("factor_effects").query("fold=='pooled' and size>0")
    f=slide("New cities benefit from spatial features across five splits",
       "Each point compares W3 with G1 versus G3. A positive difference favours G3. Seeds change the withheld cities, not the dates.","COMBINED BASELINE")
    for m,ax in enumerate(pair(f)):
        for k,c in zip(["pickup","delivery","both"],[TEAL,BLUE,RED]):
            z=a[a.scope==k]
            offset={"pickup":-.14,"delivery":0,"both":.14}[k]
            ax.plot(np.arange(5)+offset,z[f"W3G1M{m}"]-z[f"W3G3M{m}"],"o",ms=8,c=c,label=k.title())
        ax.set_xticks(range(5),["8 / 25","16 / 25","16 / 26","16 / 27","32 / 25"])
        ax.set(xlim=(-.4,4.4),ylim=(0,16),xlabel="Cities withheld  /  seed suffix")
        ax.set_title(["Without market index","With market index"][m])
    f.axes[0].set_ylabel("Reduction in MAE ($)")
    f.axes[0].legend(ncol=3,frameon=False,loc="upper left",fontsize=10)
    finish(f,book,"39_factor",True)


def prices(book,d,q):
    for i,(v,name) in enumerate([(d.posted_rate,"Posted rate ($)"),(d.rpm,"Rate per mile ($)")]):
        f=slide(["Total price has a long upper tail","Unit prices reveal two small, separated tails"][i],
          "The two panels show the same 38,477 January–August loads. The vertical axis uses a log scale to expose sparse bins.","PRICE QUALITY")
        for ax,y,t in zip(pair(f),[v,np.log(v)],[name,"Natural log of "+name.lower()]):
            ax.hist(y,bins=95,color=TEAL,log=True)
            ax.yaxis.set_major_formatter("{x:,.0f}")
            ax.set_xlabel(t)
        f.axes[0].set_ylabel("Loads per bin  ·  log scale")
        finish(f,book,["40_prices","41_rpm"][i])
    f=slide("High and low unit rates persist at similar distances",
         "Left shows all January–August loads. Right compares unit rates by distance within equipment. Boxes show the middle half, with outliers hidden.","PRICE QUALITY")
    a,b=pair(f)
    for k,c in zip(["ordinary","low","high"],[TEAL,BLUE,RED]):
        g=d[d["tail"]==k]
        a.scatter(g.distance,g.posted_rate,s=5 if k=="ordinary" else 12,c=c,alpha=.22 if k=="ordinary" else .8,label=k.title(),rasterized=True)
    a.set(xlabel="Recorded miles",ylabel="Posted rate ($)")
    a.legend(frameon=False,markerscale=2)
    for j,(k,c) in enumerate(zip(["Dry Van","Flatbed","Reefer"],[TEAL,BLUE,RED])):
        g=d[d.equipment==k]
        v=[g.rpm[g.distance.between(l,h,inclusive="right")] for l,h in [(0,500),(500,1000),(1000,1500),(1500,4000)]]
        boxes=b.boxplot(v,positions=np.arange(4)+(j-1)*.23,widths=.2,patch_artist=True,showfliers=False,
                    boxprops=dict(facecolor=c),medianprops=dict(color="white"))
        boxes["boxes"][0].set_label(k)
    b.set_xticks(range(4),["0–500","500–1k","1–1.5k",">1.5k"])
    b.set(xlabel="Recorded miles",ylabel="Rate per mile ($)",ylim=(1.3,3.6))
    b.legend(frameon=False,fontsize=10)
    finish(f,book,"42_distance")
    f=slide("Extreme rates differ by multiples of their peers",
         "Left uses the other loads on the same route with the same equipment, with at least four peers. Right uses future-window A2 predictions.","PRICE QUALITY")
    a,b=pair(f)
    r=table("peer_audit").query("peer_source=='route_2'")
    for k,c in zip(["ordinary","low","high"],[TEAL,BLUE,RED]):
        g=r[r["tail"]==k]
        a.hist(g.relative,bins=np.linspace(0,5.25,106),color=c,alpha=.85,log=True)
        h=q[q["tail"]==k]
        b.scatter(h.A2,h.posted_rate,s=6,alpha=.28 if k=="ordinary" else .8,c=c,label=k.title(),rasterized=True)
    a.yaxis.set_major_formatter("{x:,.0f}")
    a.set(xlabel="RPM / peer median RPM",ylabel="Loads  ·  log scale")
    b.set(xlabel="A2 estimate ($)",ylabel="Posted rate ($)")
    b.legend(frameon=False,markerscale=2)
    finish(f,book,"43_peers",True)
    f=slide("1.30% of loads account for 95% of squared error",
          "A2 predictions on 29,222 March–August shipments. Rates below $1 or above $5 per mile define the two tails for reporting.","ERROR CONTRIBUTION")
    a=draw(f,(.21,.24,.715,.43))
    s=table("probe_scores").query("level=='pooled' and model=='A2'").set_index("scope")
    prev=np.zeros(3)
    for k,c,name in [("ordinary",TEAL,"Ordinary"),("low",BLUE,"Below $1/mi"),("high",RED,"Above $5/mi")]:
        r=s.loc[k]
        v=np.array([100*r.n/29222,r.abs_pct,r.sq_pct])
        a.barh(range(3),v,left=prev,height=.58,color=c,label=name)
        for j,w in enumerate(v):
            if w>4:a.text(prev[j]+w/2,j,f"{w:.1f}%",ha="center",va="center",color="white",weight="bold",size=10)
        prev+=v
    a.set_yticks(range(3),["Shipments","Absolute error","Squared error"])
    a.invert_yaxis()
    a.set(xlim=(0,100),xlabel="Share of total (%)")
    a.grid(False)
    a.legend(ncol=3,frameon=False,loc="lower center",bbox_to_anchor=(.5,1))
    finish(f,book,"44_contribution",True)
    f=slide("Huber retains nearly all the benefit of exclusion",
          "Changes in overall MAE versus Huber with all loads. Intervals use 3,000 paired resamples of seven-day blocks. Lower is better.","TRAINING LOSS")
    a=draw(f,(.225,.24,.69,.49))
    s=table("paired_mae").query("scope=='all'").set_index("model").loc[["square","log","absolute","winsor","exclude"]]
    a.axvline(0,color=SUB,ls="--")
    a.errorbar(s.delta,range(5),xerr=[s.delta-s.lo,s.hi-s.delta],fmt="o",color=TEAL,capsize=4,lw=2)
    a.set_yticks(range(5),["Squared","Log + squared","Absolute","Clip + Huber","Exclude + Huber"])
    a.invert_yaxis()
    a.set(xlim=(-2,19),xlabel="Change in MAE ($ per shipment)")
    finish(f,book,"45_losses",True)


def market(book,d,q):
    v=pd.read_csv(ROOT/"data/validation.csv",usecols=["date","market_index"],parse_dates=["date"])
    f=slide("Low index values are much more common in validation",
        "Observed values only. The vertical line at 1 is descriptive. Validation contributes no labels or fitted parameters.")
    a,b=pair(f)
    for h,k,c in [(d,"Jan–Aug",TEAL),(v,"Nov–Dec",RED)]:
        a.hist(h.market_index.dropna(),bins=np.arange(.7,1.51,.025),density=True,histtype="step",lw=2.6,color=c,label=k)
    a.axvline(1,ls="--",color=SUB)
    a.legend(frameon=False)
    a.set(xlabel="Market index",ylabel="Density")
    s=table("market_distribution").query("sample!='evaluation' and month!='all'").copy()
    pos=s.month.astype(int)
    b.bar(pos,s.low_pct,color=[TEAL]*8+[RED]*2)
    b.set_xticks(pos,[*MONTHS[:8],"Nov","Dec"],rotation=40)
    b.set(ylabel="Share below 1 (%)",ylim=(0,100))
    finish(f,book,"46_shift",True)
    f=slide("The daily index rises through spring and falls in summer",
        "Daily means and monthly quartiles of supplied values. September and October are reserved. Validation values are shown only for context.")
    a,b=pair(f)
    t=table("market_daily")
    for h,k,c in [(d,"development",TEAL),(v,"validation",RED)]:
        g=t[t["sample"]==k]
        a.plot(pd.to_datetime(g.date),g["mean"],color=c,lw=1.7)
        for month,r in h.groupby(h.date.dt.month):
            b.boxplot(r.market_index.dropna(),positions=[month],widths=.65,patch_artist=True,showfliers=False,
                 boxprops=dict(facecolor=c),medianprops=dict(color="white"))
    a.set_xticks(pd.date_range("2025-01-01",periods=6,freq="2MS"),["Jan","Mar","May","Jul","Sep","Nov"])
    a.set_ylabel("Daily mean")
    b.set_xticks(pos,[*MONTHS[:8],"Nov","Dec"],rotation=40)
    b.set_ylabel("Market index")
    finish(f,book,"47_daily")
    f=slide("Missing values are more frequent in the later file",
        "Left includes unlabelled validation inputs. Right shows only historical loads, using trailing 28-day Spearman correlations.")
    a,b=pair(f)
    a.bar(pos,s.missing_pct,color=[TEAL]*8+[RED]*2)
    a.set_xticks(pos,[*MONTHS[:8],"Nov","Dec"],rotation=40)
    a.set_ylabel("Missing index (%)")
    r=table("market_rolling")
    b.plot(pd.to_datetime(r.date),r.rolling_rho,color=BLUE)
    b.set_xticks(pd.date_range("2025-02-01",periods=7,freq="MS"),MONTHS[1:8])
    b.set_ylabel("Index vs RPM  ·  rank correlation")
    b.axhline(0,c=SUB,lw=1)
    finish(f,book,"48_missing")
    f=slide("Lead and lag correlations weaken after differencing",
        "Daily mean index today versus daily median RPM. Positive lags use earlier prices. Negative lags are diagnostic only.")
    a=draw(f)
    r=table("market_lags").query("kind=='point'")
    for k,c,name in [("pearson",TEAL,"Levels"),("difference",RED,"Day-to-day changes"),("weekly_diff",BLUE,"Seven-day changes")]:
        a.plot(r.lag,r[k],color=c,lw=2,label=name)
    a.axhline(0,c=SUB,lw=1)
    a.axvline(0,c=SUB,lw=1,ls="--")
    a.set(xlabel="Lag in days",ylabel="Pearson correlation",ylim=(-.65,1.18))
    a.legend(frameon=False,ncol=3,loc="upper center")
    finish(f,book,"49_lags",True)
    f=slide("Underprediction is strongest at the low end of the index",
        "Left groups observed values into ten equal-count bins. Right compares the same fitted A2 model in bands with at least 30 loads each month.")
    a,b=pair(f)
    t=table("market_bias").query("group=='decile' and bucket!='missing' and scope=='all'")
    for k,c in [("A1",BLUE),("A2",RED)]:
        z=t[t.model==k].sort_values("index_mean")
        a.plot(z.index_mean,z["median"],"o-",color=c,label=k)
    a.axhline(0,c=SUB,ls="--")
    a.legend(frameon=False)
    a.set(xlabel="Mean index in decile",ylabel="Median signed error ($)")
    r=table("common_support")
    for k,c,label_ in [(7,TEAL,"July"),(8,RED,"August")]:
        b.plot(r.band+.0125,100*r[f"rpm_error{k}"],"o-",c=c,label=label_)
    b.set(xlabel="Index band midpoint",ylabel="Median A2 error (cents/mile)",ylim=(-7,0))
    b.legend(frameon=False,ncol=2)
    finish(f,book,"50_bias",True)
    f=slide("The market model wins five months and loses August",
        "W3 + G1 throughout. The blend gives equal weight to two independently fitted models. Every monthly score includes all shipments.")
    a=draw(f,(.095,.222,.85,.53))
    scores=table("probe_scores").query("level=='month' and scope=='all'")
    for i,(k,c,name) in enumerate([("independent",BLUE,"No index"),("huber",TEAL,"Linear index"),("blend",RED,"50/50 blend")]):
        g=scores[scores.model==k]
        a.bar(np.arange(6)+(i-1)*.25,g.mae,width=.23,color=c,label=name)
    a.set_xticks(range(6),MONTHS[2:8])
    a.set(ylabel="MAE ($ per shipment)",ylim=(0,285))
    a.legend(frameon=False,ncol=3,loc="upper center")
    finish(f,book,"51_models",True)


if __name__=="__main__":
    d=label(loads())
    q=ledger(d)
    with PdfPages(OUT/"combined_price_market_charts.pdf") as book:
        factorial(book)
        prices(book,d,q)
        market(book,d,q)
