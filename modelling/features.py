"""Fit feature blocks once per cutoff. M0 never receives a market field."""
import numpy as np
import pandas as pd
from .history import historical
from .data import holdout_inputs
from factorial import base,geo,routes


def calendar(d):
    t=d.date.dt
    pos=(t.day-1)/(t.days_in_month-1)
    return pd.DataFrame(dict(weekend=(t.weekday>=5).astype(float),day=t.day,position=pos,
        week=(t.day-1)//7+1,end=t.is_month_end.astype(float),week_sin=np.sin(2*np.pi*t.weekday/7),
        week_cos=np.cos(2*np.pi*t.weekday/7),month_sin=np.sin(2*np.pi*(t.day-1)/t.days_in_month),
        month_cos=np.cos(2*np.pi*(t.day-1)/t.days_in_month)),index=d.index)


def interactions(a,b):
    # Share strength through supported route contrasts and lane/equipment counts.
    route=routes(a)
    freq=route.value_counts()
    popular=freq.index[freq>=40]
    mix=(route+"|"+a.equipment).value_counts()
    med=a.weight.abs().median()
    def build(d):
        miles=np.log2(d.distance/500)
        weight=d.weight.abs().fillna(med)/10000
        lane=routes(d)
        x=pd.DataFrame(dict(miles_weight=miles*weight,inverse_miles=500/d.distance,
                 reverse_n=np.log1p((d.delivery+" -> "+d.pickup).map(freq).fillna(0)),
                 mix_n=np.log1p((lane+"|"+d.equipment).map(mix).fillna(0))),index=d.index)
        for k in sorted(a.equipment.unique())[1:]:
            x["miles_"+k]=miles*(d.equipment==k)
            x["weight_"+k]=weight*(d.equipment==k)
        lanes=pd.get_dummies(lane.where(lane.isin(popular)),dtype=float).reindex(columns=popular,fill_value=0.)
        return pd.concat([x,lanes.add_prefix("lane_")],axis=1)
    return build(a),build(b)


def market_cross(a,b):
    med=a.market_index.median()
    def build(d):
        s=d.market_index.fillna(med)-med
        x=pd.DataFrame(dict(market_miles=s*np.log2(d.distance/500)),index=d.index)
        for k in sorted(a.equipment.unique())[1:]:x["market_"+k]=s*(d.equipment==k)
        return x
    return build(a),build(b)


class Blocks:
    def __init__(self,a,b,restricted):
        self.a=a
        self.b=holdout_inputs(a,b,restricted)
        self.cache={}
        self.index=b.get("market_index")

    def design(self,spec,m):
        a,b=self.a,self.b
        if m:
            if self.index is None:raise ValueError("Market-inclusive inference requires market_index")
            b=b.assign(market_index=self.index)
        if m not in self.cache:self.cache[m]=base(a,b,3,m)
        x,z=self.cache[m]
        if spec=="basic":
            x=x.drop(columns=list(x.filter(regex="^weekday_")))
            z=z[x.columns]
        left,right=[x],[z]
        for ch in spec if spec!="basic" else "":
            if ch=="5" and not m:continue
            if ch not in self.cache:
                if ch=="1":
                    u,v=geo(a,b)
                    u=pd.DataFrame(u,index=a.index).add_prefix("spatial_")
                    v=pd.DataFrame(v,index=b.index).add_prefix("spatial_")
                else:
                    if ch=="2":u,v=calendar(a),calendar(b)
                    if ch=="3":u,v=interactions(a,b)
                    if ch=="4":u,v=historical(a,b)
                    if ch=="5":u,v=market_cross(a,b)
                    # Never rescale a historical training value using later labels.
                    if ch!="4":
                        mu,sd=u.mean(),u.std(ddof=0).replace(0,1)
                        u,v=(u-mu)/sd,(v-mu)/sd
                self.cache[ch]=u.add_prefix("F"+ch+"_"),v.add_prefix("F"+ch+"_")
            u,v=self.cache[ch]
            left.append(u)
            right.append(v)
        X,Z=pd.concat(left,axis=1),pd.concat(right,axis=1)
        assert X.columns.equals(Z.columns) and X.columns.is_unique and not X.isna().any().any() and not Z.isna().any().any()
        if not m:assert not any("market" in k for k in X)
        return X,Z
