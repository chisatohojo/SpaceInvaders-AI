"""Post-hoc single-frame diagnostics. Never a dependency of the policy."""
from collections import Counter,defaultdict
import numpy as np
from phase24.shots import diagnose
from phase214.detail import coords,group
from .transition import markers,near
from . import folder

GAPS=(.01,.05,.1,.5,1.)
LABELS=("[0,.01)","[.01,.05)","[.05,.1)","[.1,.5)","[.5,1)","[1,inf)")


class Measurements:
    def __init__(self,g):
        self.g=g
        self.stats=defaultdict(Counter)
        self.stage=1
        self.start=0
        self.launch={}
        self.flags={}
        self.last=None
        self.trajectory=[]
        self.value=g["dataset"]=="IL"
        self.streak=0
        self.gaps=[]
        self.latest=None

    def __call__(self,q):
        self.q=q.tolist()

    def events(self,losses):
        self.losses=losses

    def observe(self,r,clears,lives):
        n=r[17]
        q=self.q
        a=q.index(max(q))
        v=sum(q)/6
        gap=q[a]-sorted(q)[-2]
        if self.value:
            self.trajectory.append((self.stage,n,*q))
        tag=(self.stage,group(n)) if n else None
        if self.last!=(a,tag):
            if tag:
                self.stats[tag]["streaks"]+=1
            self.last=(a,tag)
        if not tag:
            return
        c=self.stats[tag]
        c["decisions"]+=1
        c["q"]+=q[a]
        c["gap"]+=gap
        c["v"]+=v
        c["fire"]+=a in (1,4,5)
        c["edge"]+=r[28] in (35,117)
        c["lives"]+=lives
        c["height"]+=r[16]
        c["nearest"]+=min((abs(r[28]-x) for line in coords(r) for x in line),default=0)
        for i,u in enumerate(q):
            c["adv"+str(i)]+=u-v
            c["adv2_"+str(i)]+=(u-v)**2
        c["a"+str(a)]+=1

    def on_frame(self,f,a,b,r):
        n=b[17]
        if n:
            tag=self.stage,group(n)
            c=self.stats[tag]
            c["frames"]+=1
            c["movement"]+=abs(r[28]-b[28])
            if n>r[17]:
                c["kills"]+=1
                c["kill_frames"]+=f-self.start
            if b[85]==246 and r[85] in (85,127):
                self.launch[f]=tag
            if near(r):
                c["near_frames"]+=1
                c["near_events"]+=not near(b)
            if (r[42]&4) and not b[42]&4 and near(r):
                self.flags[f]=tag
        if n!=r[17]:
            self.start=f
            if not n:
                self.stage+=1

    def values(self):
        data=np.array(self.trajectory)
        s,n=data[:,:2].T
        q=data[:,2:]
        v=q.mean(1)
        chosen=q.max(1)
        gap=chosen-np.partition(q,-2,axis=1)[:,-2]
        ret=np.zeros(len(q))
        for i,pts in self.g["points"]:
            ret[i-1]=pts
        for i in range(len(ret)-2,-1,-1):
            ret[i]+=.99*ret[i+1]
        assert abs(ret.mean()-self.g["mc"])<1e-8
        err=chosen-ret
        metrics=dict(chosen=chosen,maximum=chosen,minimum=q.min(1),qmean=v,gap=gap,v=v,
                     relative_gap=gap/np.maximum(1e-8,np.abs(chosen)),mc=ret,abs=np.abs(err),sq=err**2,
                     bias=err,over=np.maximum(0,err),under=np.maximum(0,-err),cross=ret*chosen,
                     qq=chosen**2,rr=ret**2,**{f"adv{i}":col-v for i,col in enumerate(q.T)})
        pre=np.zeros(len(n),bool)
        pre[:-1]=(n[:-1]==0)&(n[1:]>0)
        masks=dict(all=s>0,early=(s==1)&(n>=19),mid=(s==1)&(n<=18)&(n>6),
                   late=(s==1)&(n<=6)&(n>0),one=(s==1)&(n==1),transition=n==0,
                   after_clear=(n==0)&np.r_[True,n[:-1]>0],pre_spawn=pre,stage2=(s==2)&(n>0),
                   late2=(s==2)&(n<=6)&(n>0),stage3=s>=3)
        bins=np.searchsorted(GAPS,gap,side="right")
        masks.update({name:bins==i for i,name in enumerate(LABELS)})
        return {name:dict(n=int(mask.sum()),**{k:float(v[mask].sum()) for k,v in metrics.items()})
                for name,mask in masks.items() if mask.any()}

    def finish(self,d,shots):
        for e in self.losses:
            if e["frame"]-128 in self.flags:
                self.stats[self.flags[e["frame"]-128]]["hit_candidate"]+=1
            elif d["ground"] and e["terminal"] and e["remaining_at_loss"]:
                self.stats[self.stage,group(e["remaining_at_loss"])]["ground"]+=1
        for shot in shots:
            if shot["remaining"]:
                c=self.stats[self.launch[shot["frame"]]]
                c["shots"]+=1
                c["hits"]+=shot["result"]=="hit"
        late=[c for (s,n),c in self.stats.items() if s==1 and "-" not in n]
        return dict(groups=[dict(stage=s,remaining=n,stats=c) for (s,n),c in self.stats.items()],
                    values=self.values() if self.value else {},late_shots=sum(c["shots"] for c in late),
                    late_hits=sum(c["hits"] for c in late))


def detail(g):
    obs=Measurements(g)
    run=g["run"]
    d,shots=diagnose((run,g["dataset"],g,g["moves"],folder(run)),obs,life_penalty=0)
    return dict(run=run,step=g["step"],seed=g["seed"],dataset=g["dataset"],reason=g["reason"],
                **obs.finish(d,shots),mc_error=d["mc_error"])
