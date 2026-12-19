"""HD charts for screen sharing. All aggregations use the labelled data only."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as dates
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import StrMethodFormatter
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
import numpy as np
from geography import state_rings

OUT = Path(__file__).resolve().parents[1]/"outputs/eda"
INK, SUB, LIGHT = "#102e45", "#496376", "#dbe6eb"
TEAL, RED, BLUE = "#00796f", "#bc482d", "#355abc"
COLORS = {"Dry Van":TEAL,"Reefer":BLUE,"Flatbed":"#b95a0c"}
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct".split()
plt.rcParams.update({"font.size":13,"text.color":INK,"axes.labelcolor":SUB,
    "axes.titleweight":"bold","axes.titlepad":14,"axes.spines.top":False,
    "axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":LIGHT,
    "axes.axisbelow":True,"xtick.color":SUB,"ytick.color":SUB,"xtick.major.size":0,
    "ytick.major.size":0,"xtick.major.pad":9,"ytick.major.pad":8,"text.parse_math":False})


def page(section, title, note, legend=False):
    fig = plt.figure(figsize=(16,9),dpi=120)
    fig.text(.052,.929,"SPOTTER     /     FREIGHT RATES      •      "+section.upper(),
             size=12,color=TEAL,weight="bold")
    fig.text(.052,.842,title,size=27,weight="bold")
    fig.text(.052,.050,note,size=12.5,color=SUB)
    fig.add_artist(Line2D([.052,.95],[.101,.101],transform=fig.transFigure,color=LIGHT))
    if legend:
        fig.legend([Line2D([],[],color=c,lw=3,marker="o") for c in COLORS.values()],
                   list(COLORS),loc="upper right",bbox_to_anchor=(.96,.966),ncol=3,frameon=False)
    return fig


def axis(f, position, title):
    ax=f.add_axes(position)
    ax.set_title(title,loc="left",fontsize=16)
    ax.grid(axis="y",color=LIGHT,lw=.8)
    return ax


def save(f,book,name):
    f.text(.95,.05,name[:2],ha="right",weight="bold",color=TEAL)
    f.savefig(OUT/"charts"/(name+".png"))
    book.savefig(f)
    plt.close(f)


def dollars(a):
    a.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))


def sections(f, names):
    return [axis(f,[x,.23,.373,.48],name) for x,name in zip([.096,.576],names)]


def rates(d, eq, book):
    y=d.posted_rate
    f=page("Target distribution","A small group of high rates pulls the average up",
           f"48,000 loads   /   Middle 50%   ${y.quantile(.25):,.0f} – ${y.quantile(.75):,.0f}    /    99th percentile   ${y.quantile(.99):,.0f}    /    Skewness   {y.skew():.2f}")
    a=axis(f,[.087,.218,.518,.49],"Loads per $200 interval")
    a.hist(y,bins=np.arange(0,8001,200),color=TEAL,rwidth=.9)
    a.set_xlabel("Posted rate ($)   •   Detail through $8,000")
    a.set_xlim(0,8000)
    for v,c,lab in [(y.median(),INK,"Median"),(y.mean(),RED,"Mean")]:
        a.axvline(v,color=c,lw=2.7,ls="--",label=f"{lab}   ${v:,.0f}")
    a.legend(frameon=False,loc="upper right")
    a=axis(f,[.689,.218,.26,.49],"All rates, including extremes")
    a.plot(np.linspace(0,100,len(d)),np.sort(y),lw=3,color=BLUE)
    dollars(a)
    a.set_xlabel("Percentile")
    a.annotate(f"Max  ${y.max():,.0f}",(99.8,y.max()),xytext=(10,22500),
               arrowprops={"arrowstyle":"->","color":SUB},weight="bold")
    save(f,book,"01_target")

    f=page("Equipment mix","Dry Van leads in volume. Reefer has the highest mean rate.",
           "Bars show trip counts and means across all distances. The equipment groups have different routes and dates.",True)
    for i,(field,name,fmt) in enumerate([("trips","Loads",",.0f"),("mean_rate","Mean posted rate",",.0f"),
                                        ("mean_per_mile","Mean dollars per mile",".2f")]):
        a=axis(f,[.069+i*.312,.22,.256,.48],name)
        vals=eq.set_index("equipment").loc[list(COLORS),field]
        bars=a.bar(vals.index,vals,color=list(COLORS.values()),width=.62)
        a.set_ylim(0,vals.max()*1.22)
        a.set_yticks([])
        a.bar_label(bars,labels=[("" if i==0 else "$")+format(v,fmt) for v in vals],padding=10,
                    fontsize=16,weight="bold")
    save(f,book,"02_equipment")

    f=page("Mileage","Longer trips cost more overall and less per mile",
           "Each point is the mean for a 500-mile band, plotted at its average distance. Each load has equal weight.",True)
    a,b=sections(f,["Mean posted rate ($)","Mean price per mile ($)"])
    for e,c in COLORS.items():
        g=d[d.equipment==e].groupby("distance_band",observed=True)
        for ax,ycol in [(a,"posted_rate"),(b,"usd_mile")]:
            ax.plot(g.distance.mean(),g[ycol].mean(),color=c,lw=3,marker="o",ms=8)
            ax.set_xlabel("Distance (miles)")
    dollars(a)
    save(f,book,"03_distance")

    f=page("Rate extremes","The largest rates sit well above typical trips",
           "Dots show individual loads. All 48,000 are included. Each label gives the maximum posted rate and its mileage.",True)
    for i,(e,c) in enumerate(COLORS.items()):
        g=d[d.equipment==e]
        a=axis(f,[.083+i*.305,.22,.26,.48],e)
        a.scatter(g.distance,g.posted_rate,s=6,alpha=.27,color=c,rasterized=True,linewidth=0)
        a.set(xlim=(0,3500),ylim=(0,31000),xlabel="Miles")
        a.set_yticks(range(0,26000,5000),["$0","$5k","$10k","$15k","$20k","$25k"])
        top=g.loc[g.posted_rate.idxmax()]
        a.annotate(f"${top.posted_rate:,.0f}  /  {top.distance:,.1f} mi",(top.distance,top.posted_rate),
                   xytext=(80,28000),arrowprops={"arrowstyle":"->","color":SUB},weight="bold")
    save(f,book,"04_extremes")


def changes(d,t,book):
    f=page("Time series","Unit prices rose into June across all three types",
           "Monthly averages in 2025. Changes can reflect which routes, distances and weights were observed each month.",True)
    a,b=sections(f,["Mean posted rate ($)","Mean price per mile ($)"])
    for e,c in COLORS.items():
        g=t["monthly"].query("equipment == @e")
        for ax,col in [(a,"mean_rate"),(b,"mean_per_mile")]:
            ax.plot(MONTHS,g[col],lw=3,marker="o",color=c)
            ax.tick_params(axis="x",labelsize=11)
    dollars(a)
    save(f,book,"05_monthly")

    f=page("Daily movement","Daily posted rates vary with the mix of shipments",
           "Light lines show daily means. Dark lines show trailing 14-day averages of daily means, with each day weighted equally.",True)
    for i,(e,c) in enumerate(COLORS.items()):
        a=axis(f,[.125,.61-i*.217,.813,.166],"")
        g=t["daily"].query("equipment == @e")
        a.plot(g.date,g.mean_rate,lw=1.25,color=c,alpha=.38)
        a.plot(g.date,g.mean_rate.rolling(14,min_periods=1).mean(),lw=2.7,color=c)
        a.set_ylim(1400,3700)
        a.set_yticks([1800,2500,3200])
        dollars(a)
        a.text(.01,.84,e,transform=a.transAxes,color=c,weight="bold")
        a.xaxis.set_major_locator(dates.MonthLocator())
        a.xaxis.set_major_formatter(dates.DateFormatter("%b"))
        a.margins(x=.01)
        a.tick_params(labelbottom=i==2)
    save(f,book,"06_daily")

    f=page("Weight and price","Heavier loads have a lower average price per pound",
           "Only positive weights enter these 5,000 lb bands. Displayed bands have at least 30 trips per type. Price per pound divides by weight.",True)
    a,b=sections(f,["Mean dollars per mile","Mean cents per pound"])
    for e,c in COLORS.items():
        g=t["weight"].query("equipment == @e and trips >= 30")
        for ax,col,k in [(a,"mean_per_mile",1),(b,"mean_per_lb",100)]:
            ax.plot(g.mean_lb/1000,g[col]*k,color=c,marker="o",lw=3)
            ax.set_xlabel("Weight (thousand lb)")
    save(f,book,"07_weight")

    f=page("Distance and weight","Average posted rates by mileage and shipment weight",
           "Cell values are mean dollars. Columns are 500-mile bands. Rows are weight bands in thousands of pounds. Blank cells have <10 trips.",True)
    for i,e in enumerate(COLORS):
        a=axis(f,[.083+i*.305,.235,.261,.48],e)
        g=d[(d.equipment==e)&d.valid_lb.notna()]
        vals=g.groupby([g.valid_lb//10000,g.distance//500]).posted_rate.agg(["size","mean"])
        grid=vals["mean"].where(vals["size"]>=10).unstack().reindex(index=range(5),columns=range(7))
        a.imshow(grid,aspect="auto",cmap="Blues",origin="lower",vmin=0,vmax=7000)
        a.grid(False)
        a.set_yticks(range(5),[f"{j*10}–{j*10+10}" for j in range(5)])
        a.set_xticks(range(7),[str(j*500) for j in range(7)],rotation=35,fontsize=11)
        a.set_xlabel("Starting mileage of band")
        for (r,col),v in np.ndenumerate(grid.values):
            if np.isfinite(v):
                a.text(col,r,f"{v:.0f}",ha="center",va="center",fontsize=10.5,color=INK if v<3950 else "white")
    save(f,book,"08_weight_distance")

def network(d,geo,routes,by_route,t,book):
    f=page("Location rankings","The busiest origins and destinations differ by equipment",
           "Top four cities by trip count within each equipment type and direction. All three panels share a common scale.",True)
    for i,(e,c) in enumerate(COLORS.items()):
        for j,role in enumerate(["pickup","delivery"]):
            a=axis(f,[.152+i*.307,.527-j*.34,.169,.173],e+"  /  "+role)
            q=t[role].query("equipment == @e").nlargest(4,"trips").iloc[::-1]
            bars=a.barh(q[role],q.trips,color=c,height=.59)
            a.set(xlim=(0,840),xticks=[])
            a.tick_params(axis="y",labelsize=11)
            a.bar_label(bars,padding=5,weight="bold",fontsize=12)
            a.grid(False)
    save(f,book,"09_hubs")

    f=page("Route frequency","Dry Van leads outright on 3,115 of 4,014 routes",
           "Ten busiest directional routes. Numbers inside each segment are trip counts. Ties in total trips are ordered alphabetically.",True)
    a=axis(f,[.286,.196,.634,.529],"Number of loads on each route")
    counts=by_route.pivot(index=["pickup","delivery"],columns="equipment",values="trips")
    rows=routes.head(10).iloc[::-1]
    counts=counts.reindex(list(zip(rows.pickup,rows.delivery))).fillna(0)
    left=np.zeros(len(rows))
    for e,c in COLORS.items():
        bars=a.barh(range(10),counts[e],left=left,color=c,height=.72)
        a.bar_label(bars,label_type="center",fmt="%.0f",color="white",weight="bold",fontsize=11)
        left+=counts[e].values
    a.set_yticks(range(10),[x+" → "+y for x,y in counts.index])
    a.grid(False)
    save(f,book,"10_route_mix")

    repeated=routes.query("trips>1")
    same=by_route.query("trips>1")
    f=page("Distance audit","The same city pair rarely has a fixed mileage",
           "Spread = longest minus shortest observed trip. Across all 48,000 loads, recorded mileage is at least the supplied points’ great-circle distance.")
    a,b=sections(f,["Repeated routes  /  3,947","Repeated route and equipment groups  /  8,785"])
    for ax,g,c in [(a,repeated,TEAL),(b,same,BLUE)]:
        ax.hist(g.range_mi,bins=np.arange(0,281,10),color=c,rwidth=.9)
        ax.axvline(g.range_mi.median(),color=RED,lw=2.5,ls="--")
        ax.text(.97,.88,f"Median   {g.range_mi.median():.1f} mi\n{(g.range_mi==0).sum()} with no change",
                transform=ax.transAxes,ha="right",weight="bold",linespacing=1.6)
        ax.set_xlabel("Mileage spread (mi)")
        ax.set_ylabel("Groups")
    save(f,book,"11_distance_audit")

    rings=state_rings()
    f=page("Coordinate audit","Each city has one point, but many are displaced",
           "US Atlas state outlines   /   Plotly and supplemental city references   /   City names may be ambiguous. No coordinates were replaced.")
    a=basemap(f,rings)
    for p in geo.itertuples():
        a.plot([p.reference_lon,p.lon],[p.reference_lat,p.lat],color=SUB,lw=1,alpha=.59)
    a.scatter(geo.reference_lon,geo.reference_lat,s=32,color=TEAL,zorder=4)
    a.scatter(geo.lon,geo.lat,s=32,color=RED,zorder=5)
    f.text(.673,.703,"●   Supplied point",color=RED,weight="bold",size=15)
    f.text(.673,.654,"●   City reference",color=TEAL,weight="bold",size=15)
    f.text(.673,.535,"54 of 64",size=31,weight="bold")
    f.text(.673,.485,"over 50 miles from reference",size=14)
    for i,p in enumerate(geo.nlargest(5,"offset_mi").itertuples()):
        f.text(.673,.399-i*.052,p.Index,size=13)
        f.text(.932,.399-i*.052,f"{p.offset_mi:.0f} mi",ha="right",weight="bold")
    save(f,book,"12_coordinates")

    for i,(e,c) in enumerate(COLORS.items(),13):
        f=page("Route map   /   "+e,e+"   /   Six busiest directional routes",
               "US Atlas   •   Supplied points may be displaced. Arrows connect endpoints, not driven paths. Ties sorted alphabetically. Weights use positive lb.")
        a=basemap(f,rings)
        a.scatter(geo.lon,geo.lat,s=20,color="#8ba5b1",alpha=.8)
        tops=by_route[by_route.equipment==e].sort_values(["trips","pickup","delivery"],
                                ascending=[False,True,True]).head(6)
        for j,p in enumerate(tops.itertuples()):
            x,y=geo.loc[p.pickup,["lon","lat"]].values
            u,v=geo.loc[p.delivery,["lon","lat"]].values
            a.annotate("",xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle="-|>",
                    color=c,lw=2.6,mutation_scale=16,shrinkA=0,shrinkB=0))
            a.scatter([x],[y],color=c,s=48)
            offset={("Flatbed",0):(21,-9),("Flatbed",1):(-19,-13),
                    ("Reefer",0):(-20,-5),("Reefer",4):(-9,12),
                    ("Reefer",1):(-11,-3)}.get((e,j),(0,0))
            a.annotate(str(j+1),((x+u)/2,(y+v)/2),xytext=offset,textcoords="offset points",
                   arrowprops=dict(arrowstyle="-",color=INK,lw=1) if any(offset) else None,
                   color="white",fontsize=10.5,
                   weight="bold",ha="center",va="center",bbox=dict(boxstyle="circle,pad=.28",fc=INK,ec="white"))
            h=.72-j*.096
            f.text(.644,h,f"{j+1}   {p.pickup} → {p.delivery}",weight="bold",size=13.5,color=c)
            f.text(.666,h-.04,f"{p.trips} loads   /   ${p.mean_rate:,.0f} avg   /   {p.mean_lb:,.0f} lb avg",size=12,color=SUB)
        save(f,book,str(i)+"_map_"+e.lower().replace(" ","_"))


def basemap(f,rings):
    a=f.add_axes([.045,.155,.58,.61])
    a.add_collection(PolyCollection(rings,facecolors="#dfeaec",edgecolors="white",linewidths=.85))
    a.set(xlim=(-126,-66),ylim=(24,50),aspect=1.27)
    a.axis("off")
    return a


def diagnostics(d,corr,sig,book):
    f=page("Potential leakage","The quote signal reverses direction across months",
           "Spearman correlation with posted rate divided by miles. Near ±1 means strong rank agreement or reversal. Missing market values excluded.")
    a=axis(f,[.09,.215,.844,.49],"Monthly rank correlation with dollars per mile")
    x=np.arange(10)
    bars=a.bar(x,sig.quote_rho,width=.57,color=[TEAL if v>.5 else RED if v<-.5 else SUB for v in sig.quote_rho])
    a.axhline(0,color=INK,lw=.8)
    a.bar_label(bars,fmt="%+.2f",padding=5,weight="bold")
    a.plot(x,sig.market_rho,color=BLUE,marker="o",lw=2.4)
    a.set(ylim=(-1.25,1.25),xticks=x,xticklabels=MONTHS)
    f.text(.635,.751,"■   quote_signal",weight="bold")
    f.text(.81,.751,"●   market_index",color=BLUE,weight="bold")
    save(f,book,"16_signals")

    f=page("Quote diagnostic","The quote can mirror, invert or lose the unit rate",
           "Each dot is one load. Axes show a common detail window. Correlations use all trips in each month. The source and timing of the quote are unknown.")
    for i,m in enumerate([3,4,8]):
        g=d[d.date.dt.month==m]
        a=axis(f,[.075+i*.308,.224,.254,.474],MONTHS[m-1]+f"   /   ρ = {sig.quote_rho.iloc[m-1]:+.3f}")
        a.scatter(g.quote_signal,g.usd_mile,s=7,color=[TEAL,RED,BLUE][i],alpha=.33,linewidth=0,rasterized=True)
        a.set(xlim=(.6,3.7),ylim=(1.3,3.7),xlabel="Quote signal")
        if not i:a.set_ylabel("Posted rate per mile ($)")
    save(f,book,"17_quote_detail")

    f=page("Feature relationships","Distance dominates the ranking of total prices",
           "Spearman correlations on available observations. Dollars per mile already contains distance in the denominator. Associations are descriptive.")
    a,b=sections(f,["Posted rate","Dollars per mile"])
    for ax,outcome in [(a,"posted_rate"),(b,"usd_mile")]:
        g=corr.query("period_or_type=='All' and outcome==@outcome").iloc[:9].iloc[::-1]
        names=["Day","Quote","Market","End lon","End lat","Start lon","Start lat","Weight","Miles"]
        bars=ax.barh(names,g.spearman,color=[TEAL if v>=0 else RED for v in g.spearman],height=.65)
        ax.set_xlim(-1.17,1.23)
        ax.grid(False)
        ax.axvline(0,color=SUB,lw=.7)
        ax.bar_label(bars,fmt="%+.2f",padding=5,fontsize=11)
    save(f,book,"18_relationships")


def case_study(d,t,book):
    g=d.query("pickup=='Lexington' and delivery=='Atlanta'")
    f=page("Route detail","Lexington → Atlanta   /   39 shipments, three equipment types",
           "Each dot shows one load. Trip weights range from %.0f to %.0f lb. Dates and shipment details vary across types." %
           (g.valid_lb.min(),g.valid_lb.max()),True)
    a,b=sections(f,["Posted price by shipment date","Price per mile by shipment weight"])
    for e,c in COLORS.items():
        part=g[g.equipment==e]
        a.scatter(part.date,part.posted_rate,s=85,facecolor=c,edgecolor="white",linewidth=1)
        b.scatter(part.valid_lb/1000,part.usd_mile,s=85,facecolor=c,edgecolor="white",linewidth=1)
    a.xaxis.set_major_locator(dates.MonthLocator(interval=2))
    a.xaxis.set_major_formatter(dates.DateFormatter("%b"))
    a.set_xlabel("Shipment month in 2025")
    dollars(a)
    b.set_xlabel("Weight (thousand lb)")
    b.yaxis.set_major_formatter(StrMethodFormatter("${x:.2f}"))
    save(f,book,"19_route_detail")

    f=page("Like-for-like comparison","How do prices compare on the same route in the same month?",
           "Each paired route-month counts once. Points outside ±$1/mi are included in the statistics. Shipment weight and exact mileage still vary.")
    for ax,kind in zip(sections(f,["Reefer minus Dry Van","Flatbed minus Dry Van"]),["Reefer","Flatbed"]):
        gap=t["matched"].query("equipment==@kind").gap_usd_mile
        ax.hist(gap,bins=np.linspace(-1,1,51),rwidth=.92,color=COLORS[kind])
        ax.axvline(0,lw=1.6,color=INK)
        ax.set_xlabel("Gap between median prices per mile ($)")
        ax.set_ylabel("Route-months")
        ax.text(.025,.94,f"{len(gap):,} pairs\n{(gap>0).mean():.1%} higher\nMedian  ${gap.median():.2f}/mi",
                transform=ax.transAxes,va="top",linespacing=1.5,weight="bold",fontsize=12)
    save(f,book,"20_matched")


def render(d,geo,eq,routes,by_route,t,corr,sig):
    (OUT/"charts").mkdir(exist_ok=True)
    with PdfPages(OUT/"freight_eda.pdf") as book:
        rates(d,eq,book)
        changes(d,t,book)
        network(d,geo,routes,by_route,t,book)
        diagnostics(d,corr,sig,book)
        case_study(d,t,book)
        context(d,t,book)


def context(d,t,book):
    f=page("Time and market","Market index and unit rates move together more clearly by day",
           "Left panel uses 47,626 trips with an index. Right panel uses all 304 dates. Daily co-movement can reflect shared time trends.")
    a,b=sections(f,["Trip level   /   Spearman ρ = +0.18","Daily aggregates   /   Spearman ρ = +0.64"])
    g=d.dropna(subset=["market_index"])
    a.scatter(g.market_index,g.usd_mile,alpha=.09,linewidth=0,s=6,color=TEAL,rasterized=True)
    a.set(xlabel="Market index",ylabel="Dollars per mile",ylim=(0,14.5))
    m=t["market"]
    b.scatter(m.mean_index,m.median_rpm,alpha=.72,color=BLUE,s=30,linewidth=0)
    b.set(xlabel="Mean market index",ylabel="Median dollars per mile")
    save(f,book,"21_market")

    f=page("Weekly pattern","Thursday has the highest median unit rate for each type",
           "Medians across all observed trips on each weekday. These small differences may also reflect mileage and route mix.",True)
    a=axis(f,[.096,.215,.834,.496],"Median price per mile ($)")
    for e,c in COLORS.items():
        part=t["weekday"].query("equipment==@e")
        a.plot(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"],part.median_per_mile,color=c,lw=3,marker="o",ms=8)
    a.yaxis.set_major_formatter(StrMethodFormatter("${x:.2f}"))
    a.set_ylim(1.97,2.38)
    save(f,book,"22_weekdays")
