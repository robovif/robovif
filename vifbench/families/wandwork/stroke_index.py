"""Batched broad phases for the existing expert-stroke predicates.

Length buckets keep a long connector from making every short edge a candidate.
The exact predicates, scalar norm order and chronological event order match the
previous sequential implementation. No scoring or stroke preference is added.
"""
import numpy as np
from scipy.spatial import cKDTree
from .loop_lights import cross


def _candidate_pairs(p, margin=0.):
    """Bounding balls grouped by segment length; return old/new edge indices."""
    if len(p)<3:return np.empty((0,2),int)
    delta=np.diff(p,axis=0);half=np.linalg.norm(delta,axis=1)*.5
    middle=(p[:-1]+p[1:])*.5
    exponent=np.frexp(half)[1]
    bins=[]
    for e in np.unique(exponent):
        ix=np.flatnonzero(exponent==e)
        bins.append((ix,cKDTree(middle[ix]),float(half[ix].max())))
    pairs=[]
    for left,(a,ta,ha) in enumerate(bins):
        for right in range(left,len(bins)):
            b,tb,hb=bins[right];radius=ha+hb+margin+1e-10
            if left==right:
                local=ta.query_pairs(radius,output_type='ndarray')
                if len(local):pairs.append(np.c_[a[local[:,0]],a[local[:,1]]])
            else:
                found=ta.query_ball_tree(tb,radius)
                counts=np.fromiter((len(row) for row in found),int,len(found))
                if counts.sum():
                    ai=np.repeat(a,counts)
                    bi=b[np.concatenate([np.asarray(row,int) for row in found if row])]
                    pairs.append(np.c_[ai,bi])
    if not pairs:return np.empty((0,2),int)
    pairs=np.concatenate(pairs);pairs.sort(axis=1)
    pairs=pairs[pairs[:,1]>pairs[:,0]+1]
    if not len(pairs):return pairs
    return pairs[np.lexsort((pairs[:,0],pairs[:,1]))]


def closed_subloops(points,centers):
    p=np.asarray(points,float)[:,:2]
    p=p[np.r_[True,np.linalg.norm(np.diff(p,axis=0),axis=1)>1e-10]]
    distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    pairs=_candidate_pairs(p)
    if not len(pairs):return
    j,k=pairs.T;a=p[k];finish=p[k+1];old=p[j];end=p[j+1]
    overlap=np.all(np.minimum(old,end)<=np.maximum(a,finish)+1e-12,axis=1)&np.all(np.maximum(old,end)>=np.minimum(a,finish)-1e-12,axis=1)
    j,k=j[overlap],k[overlap];a=p[k];v=p[k+1]-a;old=p[j];w=p[j+1]-old
    denominator=cross(v,w);valid=abs(denominator)>1e-16
    t=np.divide(cross(old-a,w),denominator,out=np.full(len(w),np.inf),where=valid)
    u=np.divide(cross(old-a,v),denominator,out=np.full(len(w),np.inf),where=valid)
    hits=np.flatnonzero((t>1e-9)&(t<=1+1e-9)&(u>=-1e-9)&(u<1-1e-9))
    for current in np.unique(k[hits]):
        group=hits[k[hits]==current]
        for h in group[np.argsort(t[group])]:
            first=int(j[h]);last=int(k[h]);intersection=a[h]+t[h]*v[h]
            loop=np.vstack([intersection,p[first+1:last+1],intersection]);winding={}
            for identity,center in centers.items():
                relative=loop-center
                angle=np.arctan2(cross(relative[:-1],relative[1:]),np.sum(relative[:-1]*relative[1:],axis=1)).sum()
                turns=int(np.rint(angle/(2*np.pi)))
                if turns:winding[identity]=turns
            yield dict(first_segment=first,last_segment=last,
                first_distance_m=float(distance[first]+u[h]*np.linalg.norm(w[h])),
                last_distance_m=float(distance[last]+t[h]*np.linalg.norm(v[h])),
                point=intersection.tolist(),winding=winding,
                length_m=float(np.linalg.norm(np.diff(loop,axis=0),axis=1).sum()))


def near_empty_curls(points,centers,margin=.008,minimum_distance_m=0.):
    p=np.asarray(points,float)[:,:2]
    p=p[np.r_[True,np.linalg.norm(np.diff(p,axis=0),axis=1)>1e-10]]
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    pairs=_candidate_pairs(p,margin)
    if not len(pairs):return
    j,k=pairs.T
    keep=(s[k+1]>=minimum_distance_m)&(s[k]-s[j]>.050)
    j,k=j[keep],k[keep]
    if not len(j):return
    old=p[j];end=p[j+1];w=end-old;a=p[k];b=p[k+1];v=b-a
    # Match the original scalar norm used on the current edge, including its
    # operation order; the old-edge denominator remains the original sum.
    lengths=np.empty(len(p)-1)
    for current in np.unique(k):lengths[current]=np.linalg.norm(p[current+1]-p[current])
    lv=lengths[k];length2=np.sum(w*w,axis=1)
    ua=np.clip(np.sum((a-old)*w,axis=1)/length2,0.,1.)
    ub=np.clip(np.sum((b-old)*w,axis=1)/length2,0.,1.)
    ta=np.clip(np.sum((old-a)*v,axis=1)/(lv*lv),0.,1.)
    tb=np.clip(np.sum((end-a)*v,axis=1)/(lv*lv),0.,1.)
    oq=np.stack([old+ua[:,None]*w,old+ub[:,None]*w,old,end])
    nq=np.stack([a,b,a+ta[:,None]*v,a+tb[:,None]*v])
    distance=np.sum((oq-nq)**2,axis=2)
    all_u=np.stack([ua,ub,np.zeros(len(j)),np.ones(len(j))])
    all_t=np.stack([np.zeros(len(j)),np.ones(len(j)),ta,tb])
    eligible=(s[k]+all_t*lv)-(s[j]+all_u*np.sqrt(length2))>.050
    candidates_distance=np.where(eligible,distance,np.inf)
    choice=np.argmin(candidates_distance,axis=0);ix=np.arange(len(j))
    oldq=oq[choice,ix];newq=nq[choice,ix];u=all_u[choice,ix];t=all_t[choice,ix]
    first=s[j]+u*np.sqrt(length2);last=s[k]+t*lv
    close=(candidates_distance[choice,ix]<margin*margin)&(last-first>.050)
    denominator=cross(v,w);valid=abs(denominator)>1e-16
    ct=np.divide(cross(old-a,w),denominator,out=np.full(len(j),np.inf),where=valid)
    cu=np.divide(cross(old-a,v),denominator,out=np.full(len(j),np.inf),where=valid)
    close&=~(valid&(ct>=0)&(ct<=1)&(cu>=0)&(cu<=1))
    if not close.any():return
    empty=close.copy()
    def angle(x,y):return np.arctan2(cross(x,y),np.sum(x*y,axis=1))
    for identity,c in centers.items():
        relative=p-c
        progress=np.r_[0.,np.cumsum(np.arctan2(cross(relative[:-1],relative[1:]),np.sum(relative[:-1]*relative[1:],axis=1)))]
        sweep=progress[k]-progress[j]
        sweep-=angle(old-c,oldq-c)
        sweep+=angle(a-c,newq-c)+angle(newq-c,oldq-c)
        empty&=np.rint(sweep/(2*np.pi))==0
    candidates=np.flatnonzero(empty)
    if len(candidates):
        first_k=k[candidates].min();candidates=candidates[k[candidates]==first_k]
        h=int(candidates[np.argmin((last-first)[candidates])])
        yield dict(first_segment=int(j[h]),last_segment=int(k[h]),
            first_distance_m=float(first[h]),last_distance_m=float(last[h]),
            point=((oldq[h]+newq[h])/2).tolist(),winding={},
            length_m=float(last[h]-first[h]),gap_m=float(np.sqrt(distance[choice[h],h])))


