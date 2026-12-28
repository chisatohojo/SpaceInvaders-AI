"""Offline only. RAM labels describe visited states, never transitions used by the learner."""
import numpy as np
from phase27.evaluate import frame
from . import folder

SITUATIONS=("all","many","few","nearby","before_hit","edge","center","stage1","stage2",
            "before_loss","after_loss")
BINS=(-np.inf,-20,-10,0,5,10,15,20,25,30,40,50,75,100,150,np.inf)
ACTIONS=("noop","fire","left","right","left_fire","right_fire")
KEYS=("n","v","v2","abs_adv","adv2","range","gap","fire","left","right","edge") + tuple(
    f"{k}_{a}" for k in ("count","sum") for a in ACTIONS)


class Observer:
    def __init__(self):
        self.q=[]
        self.states=[]
        self.losses=[]

    def __call__(self,q):
        self.q.append(q)

    def observe(self,r,clears,lives):
        x=r[28]
        near=any(70<=r[j]<=94 and -5<=r[i]-x<=15 for i,j in ((83,81),(84,82)))
        self.states.append((r[17],x,near,clears,lives))

    def events(self,losses):
        self.losses=losses

    def summary(self,g):
        q=np.asarray(self.q,dtype=np.float64)
        remain,x,near,clears,lives=np.array(self.states).T
        n=len(q)
        v=q.mean(axis=1)
        adv=q-v[:,None]
        best=q.argmax(axis=1)
        selected=adv[np.arange(n),best]
        ordered=np.sort(q,axis=1)
        edge=(x==35)|(x==117)
        hit,pre,post=np.zeros((3,n),bool)
        matched=0
        for loss in self.losses:
            # Exclude the decision containing the event. Use complete paired windows.
            i=(loss["frame"]-1)//4
            if loss["nearby"]:
                anchor=i-32
                hit[max(0,anchor-15):max(0,anchor)]=True
            if i>=15 and i+15<n:
                pre[i-15:i]=True
                post[i+1:i+16]=True
                matched+=1
        mask=np.array([np.ones(n,bool),remain>=19,(remain>=1)&(remain<=6),near,hit,edge,
                       (x>=66)&(x<=86),clears==0,clears==1,pre,post],dtype=float)
        actions=np.eye(6)[best]
        features=np.column_stack((np.ones(n),v,v*v,abs(adv).mean(axis=1),(adv*adv).mean(axis=1),
                ordered[:,-1]-ordered[:,0],ordered[:,-1]-ordered[:,-2],np.isin(best,(1,4,5)),
                np.isin(best,(2,4)),np.isin(best,(3,5)),edge,actions,actions*selected[:,None]))
        assert features.shape==(n,len(KEYS))
        life=None
        if g["clears"]:
            life=int(lives[np.flatnonzero(clears)[0]]) if clears.any() else g["lives"]
        return dict(situations=(mask@features).tolist(),hist=np.histogram(v,bins=BINS)[0].tolist(),
                    paired_losses=matched,first_lives=life)


def diagnose(g):
    obs=Observer()
    row=frame(g,folder(g["run"]),obs)
    return dict(row,**obs.summary(g))


def reduce_frames(rows,key):
    metrics=np.asarray([g["situations"] for g in rows]).sum(axis=0)
    hist=np.asarray([g["hist"] for g in rows]).sum(axis=0)
    first=[g["first_lives"] for g in rows if g["first_lives"] is not None]
    lives=dict(**key,clears=len(first),mean=np.mean(first).item() if first else None,
               **{f"lives{i}":first.count(i) for i in range(4)},
               paired_losses=sum(g["paired_losses"] for g in rows))
    bins=[dict(**key,lo=str(BINS[i]),hi=str(BINS[i+1]),count=int(n)) for i,n in enumerate(hist)]
    states=[]
    for name,values in zip(SITUATIONS,metrics,strict=True):
        d=dict(zip(KEYS,values.tolist(),strict=True))
        n=int(d["n"])
        avg=lambda k:d[k]/n if n else None
        action={}
        for a in ACTIONS:
            m=int(d["count_"+a])
            action["n_"+a]=m
            action["adv_"+a]=d["sum_"+a]/m if m else None
        states.append(dict(**key,situation=name,n=n,v=avg("v"),
            v_sd=max(0,avg("v2")-avg("v")**2)**.5 if n else None,
            adv_sd=avg("adv2")**.5 if n else None,
            **{k:avg(k) for k in ("abs_adv","range","gap","fire","left","right","edge")},**action))
    return states,bins,lives
