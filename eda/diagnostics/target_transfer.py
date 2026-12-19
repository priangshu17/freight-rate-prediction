"""Shortlist fixed after the G1 time comparison. Replicate all five city designs."""
import numpy as np
from factorial import cities,routes,PLAN,splits

SHORT={"linear":[("T2","huber"),("T6","huber")],"tree":[("T2","square")]}


def scenarios(a,b,pool):
    yield "time",a,b
    held=np.random.default_rng(2025).choice(sorted(set(routes(a))),routes(a).nunique()//5,replace=False)
    train,test=a[~routes(a).isin(held)],b[routes(b).isin(held)]
    assert not set(routes(train))&set(routes(test)) and cities(test)<=cities(train)
    yield "masked",train,test
    for size,seed in PLAN:
        for i,mask in enumerate(np.random.default_rng(seed).permutation(pool).reshape(-1,size)):
            train=a[~a.pickup.isin(mask)&~a.delivery.isin(mask)]
            test=b[b.pickup.isin(mask)|b.delivery.isin(mask)]
            assert not cities(train)&set(mask)
            yield f"c{size}-{seed}-{i}",train,test


def extra_jobs(f,a,b,d,mode):
    assert mode in ("transfer","complete")
    pool=sorted(cities(next(splits(d))[1]))
    jobs=[]
    for tag,u,v in scenarios(a,b,pool):
        for g in ([3] if tag=="time" else [1,3]):
            for family,tests in SHORT.items():
                if mode=="complete":
                    if tag!="time":continue
                    tests=[("T2","square"),("T2","huber"),("T3","absolute"),("T4","square"),
                           ("T5","huber"),("T6","huber"),("T6","absolute")]
                    tag_out="extra"
                else:tag_out=tag
                for m in (0,1):
                    jobs.append((f,u,v,g,family,m,tests,tag_out))
    return jobs
