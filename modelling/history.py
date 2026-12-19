"""Online target aggregates with a day barrier and a frozen scoring snapshot."""
from bisect import insort
from collections import defaultdict
import numpy as np
import pandas as pd

LEVELS=["pickup","delivery","equipment","lane","lane_equipment"]
COLS=["prior_"+k for k in LEVELS]+["log_n_"+k for k in LEVELS]+["route_sd","cold"]


class Running:
    def __init__(self):
        self.values=[]
        self.total=0.
        self.square=0.

    def add(self,r):
        insort(self.values,r)
        self.total+=r
        self.square+=r*r

    def median(self):
        n=len(self.values)
        return (self.values[n//2]+self.values[(n-1)//2])/2

    def sd(self):
        n=len(self.values)
        return np.sqrt(max(0.,(self.square-self.total**2/n)/max(1,n-1))) if n else 0.


def historical(a,b):
    assert a.date.is_monotonic_increasing and a.date.max()<b.date.min()
    bins=defaultdict(Running)
    all_rates=Running()

    def keys(row):
        p,q,e=row.pickup,row.delivery,row.equipment
        return [("p",p),("d",q),("e",e),("r",p,q),("re",p,q,e)]

    def features(row):
        loc=[bins.get(k) for k in keys(row)]
        global_med=all_rates.median() if all_rates.values else 0.
        prior=[]
        n=[len(x.values) if x else 0 for x in loc]
        for j,count in enumerate(n):
            if j<3:parent=global_med
            elif j==3:parent=(prior[0]+prior[1])/2
            else:parent=prior[3]+prior[2]-global_med
            prior.append((count*loc[j].median()+5*parent)/(count+5) if count else parent)
        spread=(n[3]*loc[3].sd()+5*all_rates.sd())/(n[3]+5) if n[3]>1 else all_rates.sd()
        return prior+list(np.log1p(n))+[spread,int(not all_rates.values)]

    left=[]
    for _,day in a.groupby("date",sort=False):
        left.extend(features(row) for row in day.itertuples())
        for row in day.itertuples():
            r=row.posted_rate/row.distance
            all_rates.add(r)
            for k in keys(row):bins[k].add(r)
    right=[features(row) for row in b.itertuples()]
    return pd.DataFrame(left,index=a.index,columns=COLS),pd.DataFrame(right,index=b.index,columns=COLS)
