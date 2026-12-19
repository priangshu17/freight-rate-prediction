"""Descriptive EDA only. Run from the project root with python eda/analyze.py."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).parent / "assets"
OUT = ROOT / "outputs" / "eda"
TABLES = OUT / "tables"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import numpy as np
import pandas as pd

LANE = ["pickup", "delivery"]
E = "equipment"
RATE = "posted_rate"


def export(df, name):
    df.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.10g")
    return df


def miles(lat, lon, end_lat, end_lon):
    """Great-circle distance, for plausibility checks only."""
    a, b, c, d = map(np.deg2rad, (lat, lon, end_lat, end_lon))
    h = np.sin((c-a)/2)**2 + np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
    return 3958.76 * 2 * np.arcsin(np.sqrt(h.clip(0, 1)))


def locations(df):
    ends = []
    for role in LANE:
        part = df[[role, role+"_lat", role+"_lon"]].copy()
        part.columns = ["city", "lat", "lon"]
        ends.append(part.assign(role=role))
    points = pd.concat(ends, ignore_index=True)
    pairs = points.groupby(["city","lat","lon","role"]).size().unstack(fill_value=0).reset_index()
    audit = pairs.groupby("city").agg(pairs=("lat","size"), latitudes=("lat","nunique"),
                                      longitudes=("lon","nunique")).reset_index()
    geo = pairs.merge(audit).merge(pd.read_csv(ASSETS/"city_reference.csv"), how="left", on="city")
    geo["offset_mi"] = miles(geo.lat, geo.lon, geo.reference_lat, geo.reference_lon)
    export(geo.sort_values("offset_mi", ascending=False), "location_audit")
    assert geo.pairs.eq(1).all() and geo.offset_mi.notna().all(), "Revisit map lookup"
    return geo.set_index("city")


def summary(df, keys):
    """Each trip has equal weight. Only physically valid weights enter weight metrics."""
    grouped = df.groupby(keys, observed=True, dropna=False, sort=True)
    result = grouped.agg(
        trips=(RATE,"size"), first_date=("date","min"), last_date=("date","max"),
        distinct_dates=("date","nunique"), min_mi=("distance","min"), mean_mi=("distance","mean"),
        max_mi=("distance","max"), distinct_miles=("distance","nunique"),
        valid_weights=("valid_lb","count"), total_lb=("valid_lb","sum"), mean_lb=("valid_lb","mean"),
        min_rate=(RATE,"min"), mean_rate=(RATE,"mean"), median_rate=(RATE,"median"),
        max_rate=(RATE,"max"), mean_per_mile=("usd_mile","mean"), median_per_mile=("usd_mile","median"),
        mean_per_lb=("usd_lb","mean"), median_per_lb=("usd_lb","median")
    ).reset_index()
    result.loc[result.valid_weights.eq(0),"total_lb"] = np.nan
    result["range_mi"] = result.max_mi - result.min_mi
    result["range_pct_of_mean"] = 100 * result.range_mi / result.mean_mi
    assert result.trips.sum() == len(df)
    return result


def correlations(df):
    rows = []
    for period, group in [("All",df), *df.groupby("month"), *df.groupby(E)]:
        for name in ["distance","valid_lb","pickup_lat","pickup_lon","delivery_lat","delivery_lon",
                     "market_index","quote_signal","day_number","id_number"]:
            pair = group[[name,RATE,"usd_mile"]].dropna()
            for target in [RATE,"usd_mile"]:
                x,y = pair[name],pair[target]
                rows.append((period,name,target,len(pair),x.corr(y),x.rank().corr(y.rank())))
    return export(pd.DataFrame(rows, columns=["period_or_type","feature","outcome","n",
                                               "pearson","spearman"]), "correlations")


def signals(df):
    # Raw correlations can hide a relation to the unit rate that changes by month.
    records = []
    for month, g in df.groupby("month"):
        q, u, m = g.quote_signal, g.usd_mile, g.market_index
        valid = g.dropna(subset=["market_index"])
        records.append(dict(month=month, trips=len(g), quote_rho=q.rank().corr(u.rank()),
                            market_rho=valid.market_index.rank().corr(valid.usd_mile.rank()),
                            mean_market=m.mean(), missing_market=m.isna().sum(),
                            median_abs_gap=(q-u).abs().median(), median_sum=(q+u).median(),
                            sum_mad=(q+u-(q+u).median()).abs().median(),
                            pct_gap_le_005=100*((q-u).abs()<=.05).mean()))
    return export(pd.DataFrame(records), "monthly_signals")


def matched_comparisons(monthly):
    """Each shared route-month contributes once, regardless of load volume."""
    groups = monthly.pivot(index=[*LANE, "month"], columns=E, values="median_per_mile")
    records = []
    for kind in ["Reefer", "Flatbed"]:
        delta = (groups[kind] - groups["Dry Van"]).dropna()
        records.append(delta.rename("gap_usd_mile").reset_index().assign(equipment=kind))
    pairs = export(pd.concat(records, ignore_index=True), "matched_route_month")
    print(pairs.groupby(E).gap_usd_mile.agg(["size", "median", lambda x: (x > 0).mean()]))
    return pairs


def prepare(df, geo):
    df["month"] = df.date.dt.strftime("%Y-%m")
    df["day_number"] = (df.date-df.date.min()).dt.days
    df["weekday"] = df.date.dt.dayofweek
    df["id_number"] = df.load_id.str[3:].astype(int)
    df["weight_status"] = np.select([df.weight.isna(),df.weight.lt(0),df.weight.eq(0)],
                                    ["missing","negative","zero"],default="valid")
    df["valid_lb"] = df.weight.where(df.weight.gt(0))
    df["usd_mile"] = df.posted_rate / df.distance.where(df.distance.gt(0))
    df["usd_lb"] = df.posted_rate / df.valid_lb
    df["straight_mi"] = miles(df.pickup_lat,df.pickup_lon,df.delivery_lat,df.delivery_lon)
    df["reference_mi"] = miles(*(df[role].map(geo["reference_"+axis])
                                 for role in LANE for axis in ["lat","lon"]))
    df["below_straight"] = df.distance < df.straight_mi
    df["distance_band"] = pd.cut(df.distance,range(0,4001,500),right=False)
    df["weight_band"] = pd.cut(df.valid_lb,range(0,55000,5000),right=False)
    assert df.distance_band.notna().all() and df.weight_band.notna().equals(df.valid_lb.notna())
    export(df.sort_values([E,*LANE,"date","load_id"]), "trip_rates")
    return df


def analyze():
    TABLES.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT/"data/train_test.csv", parse_dates=["date"])
    assert len(data)==48000 and data.load_id.is_unique and data.posted_rate.gt(0).all()
    export(pd.DataFrame({"field":data.columns,"missing":data.isna().sum().values,
                         "distinct":data.nunique().values}),"schema")
    print("Duplicates excluding ID",data.drop(columns="load_id").duplicated().sum())
    geo = locations(data)
    df = prepare(data,geo)
    targets = []
    for group, g in [("All",df), *df.groupby(E)]:
        y = g.posted_rate
        p = y.describe(percentiles=[.01,.05,.25,.5,.75,.9,.95,.99,.999]).to_dict()
        targets.append({E:group,**p,"skew":y.skew(),"above_p99":(y>y.quantile(.99)).sum()})
    export(pd.DataFrame(targets),"target_distribution")
    eq = summary(df,[E])
    eq["share_pct"] = eq.trips/len(df)*100
    eq = eq.merge(pd.crosstab(df.equipment,df.weight_status).reset_index(),on=E)
    export(eq,"equipment")
    export(df.loc[df.posted_rate.eq(df.groupby(E).posted_rate.transform("max"))],"max_rate_trips")
    # The mean is a group statistic. Report the nearest observed example separately.
    gap = (df.posted_rate-df.groupby(E).posted_rate.transform("mean")).abs()
    export(df.loc[gap.groupby(df.equipment).idxmin()],"nearest_mean_examples")
    by_route = summary(df,[*LANE,E])
    by_route["rank_by_trips"] = by_route.groupby(LANE).trips.rank(method="min",ascending=False)
    export(by_route.sort_values([*LANE,"rank_by_trips"]), "route_equipment")
    leaders = by_route.query("rank_by_trips == 1").groupby(LANE)[E].agg(" / ".join)
    checks = df.groupby(LANE).agg(straight_mi=("straight_mi","first"),
                                  reference_mi=("reference_mi","first"),
                                  below_straight=("below_straight","sum"))
    routes = summary(df,LANE).merge(leaders.rename("most_frequent"),on=LANE).merge(checks,on=LANE)
    routes = routes.sort_values(["trips",*LANE],ascending=[False,True,True])
    export(routes,"routes")
    # The opposite direction is a distinct shipment. Also audit pooled city pairs.
    pairs = np.sort(df[LANE].values, axis=1)
    export(summary(df.assign(city_a=pairs[:,0],city_b=pairs[:,1]),["city_a","city_b"]),"city_pairs")
    tables = {}
    for filename, dims in {"pickup":[E,"pickup"],"delivery":[E,"delivery"],
            "monthly_pickup":[E,"month","pickup"],"monthly_delivery":[E,"month","delivery"],
            "monthly_route":[E,*LANE,"month"],"daily":[E,"date"],"monthly":[E,"month"],
            "weekday":[E,"weekday"],"distance":[E,"distance_band"],"weight":[E,"weight_band"],
            "weight_distance":[E,"distance_band","weight_band"]}.items():
        sample = df[df.valid_lb.notna()] if "weight_band" in dims else df
        tables[filename] = export(summary(sample,dims),filename)
    tables["matched"] = matched_comparisons(tables["monthly_route"])
    corr, sig = correlations(df), signals(df)
    market = df.groupby("date").agg(trips=(RATE,"size"), observed=("market_index","count"),
                                   mean_index=("market_index","mean"), median_rpm=("usd_mile","median"))
    tables["market"] = export(market.reset_index(), "daily_market")
    print(eq.to_string(index=False))
    print(sig.round(4).to_string(index=False))
    print(corr.query("period_or_type=='All'").round(4).to_string(index=False))
    print("Offsets >50mi", (geo.offset_mi>50).sum(), "median",geo.offset_mi.median(),
          "shorter than straight",df.below_straight.sum(),"across",routes.below_straight.gt(0).sum())
    print("Leaders",routes.most_frequent.value_counts())
    from charts import render
    from explorer import build
    render(df,geo,eq,routes,by_route,tables,corr,sig)
    build(df,geo,OUT)


if __name__ == "__main__":
    analyze()
