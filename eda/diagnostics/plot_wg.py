"""Weight and spatial checks, continuing the presentation figure series."""
from plots import (draw, page, table, finish, plt, TEAL, BLUE, RED, SUB, GRID,
                   MONTHS, OUT, PdfPages, np, pd, read_loads, ROOT)
from weight_geo import points, REF, geometry, reference
import sys
sys.path.insert(0,str(ROOT/"eda"))
from geography import state_rings
from matplotlib.collections import PolyCollection


def pair(f):
    return [draw(f,(x,.24,.355,.43)) for x in (.10,.58)]


def weight_figures(d,book):
    f=page("Negative weights have plausible magnitudes",
           "Both scales use pounds. Each distribution is normalised separately. The largest gap between cumulative shares is 4.10 points.","WEIGHT QUALITY")
    a,b=pair(f)
    for v,c,label in [(d.weight[d.weight>0],TEAL,"Positive   (47,408)"),(-d.weight[d.weight<0],RED,"Absolute negative   (292)")]:
        a.hist(v,bins=np.arange(5000,50001,2500),weights=np.full(len(v),100/len(v)),histtype="step",lw=2.3,color=c,label=label)
        b.step(np.sort(v),100*np.arange(1,len(v)+1)/len(v),where="post",lw=2.1,color=c)
    for ax,title in zip([a,b],["Share per 2,500 lb band (%)","Cumulative share (%)"]):
        ax.set_title(title,loc="left")
        ax.set_xticks([10000,20000,30000,40000],["10k","20k","30k","40k"])
        ax.set_xlabel("Weight magnitude (lb)")
    f.legend(*a.get_legend_handles_labels(),loc="center",bbox_to_anchor=(.5,.765),frameon=False,ncol=2)
    finish(f,book,"31_weight_distributions",True)

    f=page("Negative entries occur in every month and equipment type",
           "Boxes span the middle 50%, with median lines and 1.5 IQR whiskers. Monthly percentages exclude missing weights.","WEIGHT QUALITY")
    a,b=pair(f)
    for j,(key,c,label) in enumerate([(True,TEAL,"Positive"),(False,RED,"Absolute negative")]):
        vals=[g.weight[g.weight.gt(0)==key].abs().dropna()/1000 for _,g in d.groupby("equipment")]
        a.boxplot(vals,positions=np.arange(3)+(.16 if j else -.16),widths=.25,showfliers=False,
                  patch_artist=True,boxprops=dict(facecolor=c),medianprops=dict(color="white",lw=2))
        a.plot([],[],color=c,lw=5,label=label)
    a.set_xticks(range(3),sorted(d.equipment.unique()))
    a.set_title("Weight magnitude (thousand lb)",loc="left")
    f.legend(*a.get_legend_handles_labels(),loc="center",bbox_to_anchor=(.5,.766),frameon=False,ncol=2)
    v=table("negative_by_month")
    b.bar(MONTHS,100*v["mean"],color=RED)
    b.set_title("Negative share of recorded weights (%)",loc="left")
    b.tick_params(axis="x",labelsize=9)
    finish(f,book,"32_weight_groups")

    f=page("The treatment gap depends on the evaluation window",
           "Changes are relative to treating negatives as missing. Below zero favours the alternative. Only 172 negative entries were scored.","WEIGHT QUALITY")
    t=table("weight_scores")
    a=draw(f,(.11,.235,.81,.44))
    m=t[t.scope=="negative"].pivot(index="fold",columns="model",values="mae").loc[["F1","F2","F3","pooled"]]
    for j,(k,label,c) in enumerate([("W2","Magnitude",BLUE),("W3","Magnitude + flag",TEAL),("W4","No weight",RED)]):
        bars=a.bar(np.arange(4)+(j-1)*.24,m[k]-m.W1,.22,color=c,label=label)
        a.bar_label(bars,fmt="%+.2f",padding=3,size=10)
    a.axhline(0,color=SUB,lw=1)
    a.set(ylim=(-15,11),ylabel="Change in MAE ($)")
    a.set_xticks(range(4),["Mar–Apr  /  65","May–Jun  /  70","Jul–Aug  /  37","Pooled  /  172"])
    a.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,1.01),frameon=False)
    finish(f,book,"33_weight_treatments",True)


def maps(d,book):
    f=page("Consistent city labels can still have displaced coordinates",
           "US Atlas outlines. Lines show separation from approximate city references, not freight routes. No training coordinates were replaced.","GEOGRAPHY")
    a=f.add_axes([.042,.137,.63,.66])
    a.add_collection(PolyCollection(state_rings(),facecolors="#deeaed",edgecolors="white"))
    a.set(xlim=(-126,-66),ylim=(24,50),aspect=1.27)
    a.axis("off")
    g=points(d).join(REF,on="city")
    a.plot([g.lon,g.reference_lon],[g.lat,g.reference_lat],color=SUB,lw=1)
    a.scatter(g.lon,g.lat,c=RED,s=28,zorder=3)
    a.scatter(g.reference_lon,g.reference_lat,c=TEAL,s=28,zorder=3)
    for i,(text,c) in enumerate([("●   Supplied",RED),("●   City reference",TEAL),("64 unique cities",SUB),
                                  ("54 offsets above 50 mi",SUB),("126.9 mi median offset",SUB)]):
        f.text(.682,.68-i*.097,text,color=c,size=14,weight="bold")
    finish(f,book,"34_locations")

    f=page("Supplied endpoints align more closely with trip mileage",
           "Same 48,000 labelled loads on both panels. The dashed line marks equality. A point below the line is shorter than the straight-line distance.","GEOGRAPHY")
    for ax,key,title,c in zip(pair(f),["supplied","reference"],["Supplied points","Reference city centres"],[TEAL,RED]):
        xy=geometry(d if key=="supplied" else reference(d).assign(distance=d.distance)).straight
        ax.scatter(xy,d.distance,s=3,alpha=.13,color=c,rasterized=True,lw=0)
        ax.plot([0,3500],[0,3500],ls="--",color=SUB,lw=1)
        ax.set(xlim=(0,3500),ylim=(0,3500),xlabel="Straight-line miles",ylabel="Recorded miles")
        ax.set_title(title,loc="left")
        ax.text(.04,.88,f"{sum(xy.values>d.distance.values):,} below line",transform=ax.transAxes,weight="bold")
    finish(f,book,"35_haversine",True)

    f=page("Repeated routes retain substantial mileage variation",
           "Left panel shows ratios up to 1.6 for legibility. Right panel includes all 3,947 repeated directional routes in the labelled data.","GEOGRAPHY")
    a,b=pair(f)
    for name,c in [("train",TEAL),("validation",BLUE)]:
        g=table("spatial_rows_"+name)
        a.hist(g.ratio,bins=np.arange(1,1.61,.01),weights=np.full(len(g),100/len(g)),histtype="step",lw=2,color=c,label=name.title())
    a.set(xlabel="Recorded / straight-line miles",ylabel="Share of loads (%)")
    a.legend(frameon=False)
    x=table("route_check_train").query("size>1").spread
    b.hist(x,bins=np.arange(0,281,10),color=TEAL,rwidth=.9)
    b.axvline(x.median(),color=RED,ls="--",label="Median 49.5 mi")
    b.legend(frameon=False)
    b.set(xlabel="Longest minus shortest trip (mi)",ylabel="Routes")
    finish(f,book,"36_mileage")

    f=page("The time splits miss eight new validation cities",
           "No new city appeared in March–August. Of 12,000 validation loads, 725 have a new pickup and 722 a new delivery. None has two new cities.","SPATIAL COVERAGE")
    a=draw(f)
    v=table("unseen_cities")
    for i,(k,c) in enumerate([("pickups",TEAL),("deliveries",BLUE)]):
        bars=a.bar(np.arange(8)+(i-.5)*.36,v[k],width=.34,color=c,label=k.title())
        a.bar_label(bars,padding=3,size=10)
    a.set_xticks(range(8),v.city,fontsize=10)
    a.set(ylabel="Unlabelled shipments",ylim=(0,145))
    a.legend(ncol=2,frameon=False)
    finish(f,book,"37_coverage")

    f=page("Spatial features help most when a city is unseen",
           "Within each row, models score identical loads. City tests overlap across rows. Lower mean absolute error is better.","SPATIAL HOLDOUT")
    a=draw(f,(.215,.235,.692,.435))
    m=table("geo_scores").query("fold=='pooled'").pivot(index="scope",columns="model",values="mae")
    m=m.loc[["both","delivery","pickup","route_mask","new_route","known"]]
    for i,(k,c,l) in enumerate([("G1",SUB,"Names"),("G2",BLUE,"Coordinates"),("G3",TEAL,"Engineered"),("G4",RED,"Reference")]):
        a.scatter(m[k],np.arange(6)+(i-1.5)*.145,color=c,label=k+" "+l,s=48)
    a.set_yticks(range(6),["Both cities new","New delivery","New pickup","Masked route","New route","Known route"])
    a.set_xlabel("MAE per shipment ($)")
    a.grid(axis="x",color=GRID)
    a.legend(loc="lower center",bbox_to_anchor=(.45,1.04),ncol=4,frameon=False,fontsize=10)
    finish(f,book,"38_transfer",True)


if __name__=="__main__":
    d=read_loads()
    with PdfPages(OUT/"weight_geography_charts.pdf") as book:
        weight_figures(d,book)
        maps(d,book)
