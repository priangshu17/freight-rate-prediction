"""Market diagnostics. Future inputs enter distribution summaries only."""
import numpy as np
import pandas as pd
from scipy import stats
from tails import label,ledger
from factorial import loads
from probes import MARKETS
from backtest import ROOT,export,INPUTS


def distribution(d,q):
    v=pd.read_csv(ROOT/"data/validation.csv",usecols=["date","market_index"],parse_dates=["date"])
    assert not set(["market_index","quote_signal"]) & set(pd.read_csv(ROOT/"data/december_chart_inputs.csv",nrows=0))
    summary=[]
    daily=[]
    for name,g in [("development",d),("evaluation",q),("validation",v)]:
        if name!="evaluation":
            t=g.groupby("date").market_index.agg(["mean","median","std","size","count"])
            daily.append(t.assign(sample=name))
        for month,h in [("all",g),*g.groupby(g.date.dt.month)]:
            x=h.market_index.dropna()
            summary.append(dict(sample=name,month=month,n=len(h),missing=len(h)-len(x),missing_pct=h.market_index.isna().mean()*100,
                low_pct=100*(x<1).mean(),mean=x.mean(),sd=x.std(),minimum=x.min(),maximum=x.max(),median=x.median()))
    s=pd.DataFrame(summary)
    export(s,"market_distribution")
    export(pd.concat(daily).reset_index(),"market_daily")
    print(s.query("month=='all' or month in [11,12]").round(5).to_string(index=False))
    rows=[]
    for name,g in [("development",d),("evaluation",q)]:
        x,y=g.market_index.dropna(),v.market_index.dropna()
        bins=np.r_[-np.inf,x.quantile(np.arange(1,10)/10),np.inf]
        def frac(z):
            c=np.histogram(z,bins=bins)[0]+.5
            return c/c.sum()
        p,r=frac(x),frac(y)
        export(pd.DataFrame(dict(lo=bins[:-1],hi=bins[1:],source=p,validation=r)),"psi_"+name)
        rows.append(dict(sample=name,ks=stats.ks_2samp(x,y).statistic,wasserstein=stats.wasserstein_distance(x,y),
            smd=(y.mean()-x.mean())/np.sqrt((x.var()+y.var())/2),psi=sum((p-r)*np.log(p/r)),
            outside_pct=100*(~y.between(x.min(),x.max())).mean()))
    export(pd.DataFrame(rows),"market_shift")
    print(rows)


def residuals(q):
    s=q.market_index
    q["range"]=pd.cut(s,[-np.inf,.85,.9,.95,1,1.05,1.1,1.2,1.3,np.inf],right=False).astype(str).replace("nan","missing")
    q["decile"]=pd.qcut(s,10).astype(str).replace("nan","missing")
    q["regime"]=np.select([s.isna(),s<1],["missing","below"],default="upper")
    q["availability"]=np.where(s.isna(),"missing","observed")
    rows=[]
    for key in ["regime","range","decile","month","availability","equipment","miles",["month","regime"],
                ["equipment","regime"],["miles","regime"],["month","availability"]]:
        for period,g in q.groupby(key):
            for scope,h in [("all",g),("ordinary",g[~g.extreme])]:
                if not len(h): continue
                for model in ["A1","A2"]+MARKETS:
                    e=h[model]-h.posted_rate
                    rows.append(dict(group=key if isinstance(key,str) else "_".join(key),bucket=str(period) if not isinstance(period,tuple)
                        else "|".join(map(str,period)),scope=scope,model=model,n=len(h),index_mean=h.market_index.mean(),
                        mae=e.abs().mean(),rmse=np.sqrt((e*e).mean()),bias=e.mean(),median=e.median(),
                        under_pct=100*e.lt(0).mean(),rpm_bias=(e/h.distance).mean(),rpm=h.rpm.median()))
    a=pd.DataFrame(rows)
    export(a,"market_bias")
    print(a.query("group=='regime' and scope=='all' and model in ['A1','A2']").round(3).to_string(index=False))
    g=q[q.pickup.eq("Lexington")&q.delivery.eq("Fort Wayne")&q.equipment.eq("Dry Van")]
    export(g[["load_id"]+INPUTS+["posted_rate","independent"]],"restricted_lane")


def patterns(d,q):
    a=d.dropna(subset=["market_index"]).copy()
    a["magnitude"]=a.weight.abs()
    rows=[]
    for period,g in [("all",a),*a.groupby("month")]:
        x=g.market_index
        within=x-g.groupby("date").market_index.transform("mean")
        y=g.rpm-g.groupby("date").rpm.transform("mean")
        rows.append(dict(month=period,n=len(g),pearson=x.corr(g.rpm),spearman=x.corr(g.rpm,"spearman"),
             price=x.corr(g.posted_rate,"spearman"),distance=x.corr(g.distance,"spearman"),
             within_day=within.corr(y),within_share=within.var()/x.var(),
             route_share=(x-g.groupby("route").market_index.transform("mean")).var()/x.var()))
    export(pd.DataFrame(rows),"market_relations")
    for key in ["route","equipment","miles"]:
        export(a.groupby(key).market_index.describe().reset_index(),"index_by_"+key)
    daily=a.groupby("date").market_index.mean().to_frame("index_mean")
    daily["rpm"]=d.groupby("date").rpm.median()
    daily["rolling_rho"]=[a.loc[a.date.between(t-pd.Timedelta(days=27),t),["rpm","market_index"]].corr("spearman").iloc[0,1]
                         if i>=27 else np.nan for i,t in enumerate(daily.index)]
    export(daily.reset_index(),"market_rolling")
    rows=[]
    assert len(daily)==243
    x,y=daily.index_mean,daily.rpm
    for n in range(-30,31):
        for kind,z in [("point",y.shift(n)),("trailing",y.shift(1).rolling(max(n,1)).median())]:
            if kind=="trailing" and n not in (7,14,30):continue
            rows.append(dict(lag=n,kind=kind,n=z.count(),pearson=x.corr(z),rho=x.corr(z,"spearman"),
                   difference=x.diff().corr(z.diff()),weekly_diff=x.diff(7).corr(z.diff(7)),
                   month_centered=(x-x.groupby(x.index.month).transform("mean")).corr(z-z.groupby(z.index.month).transform("mean"))))
    export(pd.DataFrame(rows),"market_lags")
    # Residual response after a market-free model adjusts for mix. No future inputs.
    c=q[~q.extreme & q.market_index.notna()].copy()
    c["unexplained"]=(c.posted_rate-c.independent)/c.distance
    rows=[]
    for m,h in [("all",c),*c.groupby("month")]:
        for k in ["raw","month","date"]:
            z=h[["market_index","unexplained"]]
            if k!="raw":z=z-z.groupby(h[k]).transform("mean")
            rows.append(dict(month=m,center=k,n=len(h),slope=stats.linregress(z.market_index,z.unexplained).slope,
                 rho=z.market_index.corr(z.unexplained,"spearman")))
    export(pd.DataFrame(rows),"calendar_adjustment")
    a=d.assign(missing=d.market_index.isna())
    g=a.groupby("missing")
    export(g.agg(n=("rpm","size"),median=("rpm","median"),mean=("rpm","mean"),distance=("distance","median"),
                 rate=("posted_rate","median"),extreme=("extreme","mean")).reset_index(),"market_missing")
    rows=[]
    for k in ["month","equipment","miles","pickup","delivery"]:
        t=pd.crosstab(a[k],a.missing)
        chi,p,df,_=stats.chi2_contingency(t)
        rows.append(dict(test=k,stat=chi,p=p,df=df))
    for name,x,col in [("rpm",a,"rpm"),("price",a,"posted_rate"),("independent_error",q.assign(
          missing=q.market_index.isna(),err=(q.independent-q.posted_rate)/q.distance),"err")]:
        t=stats.mannwhitneyu(x.loc[x.missing,col],x.loc[~x.missing,col])
        rows.append(dict(test=name,stat=t.statistic,p=t.pvalue))
    export(pd.DataFrame(rows),"missing_tests")


if __name__=="__main__":
    d=label(loads())
    q=ledger(d)
    distribution(d,q)
    residuals(q)
    patterns(d,q)
