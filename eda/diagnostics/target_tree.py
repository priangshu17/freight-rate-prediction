"""Fixed histogram gradient boosting. No feature or threshold selection on future rows."""
import numpy as np

ROUNDS, DEPTH, RATE, MIN_LEAF, BINS = 64, 3, .10, 30, 64


def encode(x,z,bins=BINS):
    # Each active binary value needs one histogram entry. Reconstruct zero counts by subtraction.
    fields,follow,idx,code,segments=[],[],[],[],[]
    offset=0
    for u,v in zip(x.T,z.T):
        levels=np.unique(u)
        if len(levels)<2:continue
        if len(levels)<=bins:
            cuts=(levels[1:]+levels[:-1])/2
        else:
            cuts=np.unique(np.quantile(u,np.arange(1,bins)/bins))
        a,b=[np.searchsorted(cuts,w,side="right") for w in (u,v)]
        fields.append(a)
        follow.append(b)
        rows=np.flatnonzero(a)
        idx.append(rows)
        code.append(offset+a[rows]-1)
        segments.append(len(cuts))
        offset+=len(cuts)
    # Reorder by load for cache locality. For threshold k, the right child has bin > k.
    row=np.concatenate(idx)
    order=np.argsort(row,kind="stable")
    sizes=np.array(segments)
    return (np.stack(fields).astype("uint8"),np.stack(follow).astype("uint8"),
            row[order],np.concatenate(code)[order],np.repeat(np.arange(len(sizes)),sizes),
            np.arange(offset)-np.repeat(sizes.cumsum()-sizes,sizes),np.repeat(sizes.cumsum(),sizes))


def location(r,w,loss):
    if loss=="square":return np.average(r,weights=w)
    if loss=="absolute":
        if w.min()==w.max():return np.median(r)
        order=np.argsort(r)
        return r[order[np.searchsorted(w[order].cumsum(),w.sum()/2)]]
    # Solve the Huber score equation by bisection over the clipped interval around the median.
    assert w.min()==w.max()
    mid=np.median(r)
    lo,hi=mid-.1,mid+.1
    for _ in range(21):
        m=(lo+hi)/2
        if np.clip(r-m,-.1,.1).sum()>0:lo=m
        else:hi=m
    return (lo+hi)/2


def partition(encoded,weights,grad,depth_limit=DEPTH,min_leaf=MIN_LEAF):
    x,z,rows,code,feature,threshold,end=encoded
    nodes=np.zeros(x.shape[1],int)
    future=np.zeros(z.shape[1],int)
    width=len(feature)
    for depth in range(depth_limit):
        n=2**depth
        key=code+nodes[rows]*width
        def hist(v):
            buckets=np.bincount(key,weights=v[rows],minlength=n*width).reshape(n,width)
            cum=np.pad(buckets[:,::-1].cumsum(axis=1)[:,::-1],((0,0),(0,1)))
            return cum[:,:-1]-cum[:,end]
        def total(v):
            return np.bincount(nodes,weights=v,minlength=n)[:,None]
        count=np.ones(len(nodes))
        nr=hist(count)
        ok=(nr>=min_leaf)&(total(count)-nr>=min_leaf)
        wr=nr if weights is None else hist(weights)
        wl=total(count if weights is None else weights)-wr
        gr=hist(grad)
        gl=total(grad)-gr
        score=gr**2/np.maximum(wr,1e-12)+gl**2/np.maximum(wl,1e-12)
        best=np.where(ok,score,-np.inf).argmax(axis=1)
        active=ok.any(axis=1)
        def update(data,j):
            k=best[j]
            right=data[feature[k],np.arange(len(j))]>threshold[k]
            return 2*j+(active[j]&right)
        nodes,future=update(x,nodes),update(z,future)
    return nodes,future


def boost(encoded,y,w,loss,rounds=ROUNDS,depth=DEPTH,rate=RATE,min_leaf=MIN_LEAF):
    start=location(y,w,loss)
    fit=np.full(len(y),start)
    pred=np.full(encoded[1].shape[1],start)
    weights=None if np.all(w==1) else w
    for _ in range(rounds):
        r=y-fit
        g={"square":r,"absolute":np.sign(r),"huber":np.clip(r,-.1,.1)}[loss]
        j,k=partition(encoded,weights,g*w,depth,min_leaf)
        step=np.zeros(2**depth)
        for b in np.unique(j):
            mask=j==b
            step[b]=rate*location(r[mask],w[mask],loss)
        fit+=step[j]
        pred+=step[k]
    return pred
