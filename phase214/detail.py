"""Read-only diagnostics, never used by training. Frame numbers count completed ALE frames."""
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from phase29.playback import infer

BINS=("36-19","18-7","6","5","4","3","2","1")


def group(n):
    return "36-19" if n>=19 else "18-7" if n>=7 else str(n)


@lru_cache(maxsize=8192)
def row(base,mask):
    return tuple(base+16*j for j in range(6) if mask>>j&1)


def coords(r):
    return tuple(row(r[26],m) for m in r[18:24])


def change(net,x,y,scope,frame,b,r,off=False):
    def layers(z):
        a=infer(net,z)
        if off:
            u=a["x"]
            u[512:]=0
            a=infer(list(net),u)
        return a
    a,c=layers(x),layers(y)
    distance=lambda k,start=0:float(np.linalg.norm(a[k][start:]-c[k][start:]))
    return dict(scope=scope,frame=frame,left=b[17],same=coords(b)==coords(r),
        input=distance("x"),extra=distance("x",512),latest=float(np.linalg.norm(a["x"][620:]-c["x"][620:])),
        hidden=distance("h"),v=float(c["v"][0]-a["v"][0]),q=distance("q"),
        **{f"q{i}":float(d) for i,d in enumerate(c["q"]-a["q"])},
        switch=int(a["q"].argmax()!=c["q"].argmax()))


class Events:
    def __init__(self,g):
        self.g=g
        self.stage=1
        self.timeline=[]
        self.groups=defaultdict(Counter)
        self.changes=[]
        self.last=None
        self.start=0
        self.streak=self.longest=self.outward=self.edge=0
        self.off=g["dataset"]=="ablation"
        self.direction=0
        self.launch={}
        self.last_time=None

    def __call__(self,q):
        pass

    def events(self,events):
        self.losses=events

    def observe(self,r,clears,lives):
        if self.last is not None:
            b,obs=self.last
            if r[17]==b[17] and b[18:24]!=r[18:24]:
                self.changes.append(change(self.net,obs,self.obs,"decision",self.f,b,r,self.off))
            if r[17]==b[17] and r[18:24]==b[18:24] and r[26]!=b[26]:
                self.direction=1 if r[26]>b[26] else -1
        self.last=r,self.obs
        a=self.action
        self.edge+=r[28] in (35,117)
        self.outward+=int((r[28]==35 and a in (2,4)) or (r[28]==117 and a in (3,5)))
        if r[17]:
            c=self.groups[self.stage,group(r[17])]
            c["decisions"]+=1
            c["q"]+=self.q
            c["v"]+=self.v
            c["adv"]+=self.q-self.v
            c["gap"]+=self.gap
            xs=[x for line in coords(r) for x in line]
            distance=min(abs(r[28]-x) for x in xs)
            c["nearest"]+=distance
            c["overlap"]+=distance<=6
            c["span"]+=max(xs)-min(xs)
            c["sparse"]+=distance>12
            c["sparse_fire"]+=distance>12 and a in (1,4,5)
            c["aligned_fire"]+=distance<=12 and a in (1,4,5)
            for x in xs:
                c[f"x{x//16}"]+=1

    def decision(self,net,obs,q,frame):
        self.net,self.obs,self.f=net,obs,frame
        a=int(q.argmax())
        self.streak=self.streak+1 if a==getattr(self,"action",None) else 1
        self.longest=max(self.longest,self.streak)
        self.action=a
        self.q=float(q[a])
        # Dueling aggregation: V = mean of the six unrounded action values.
        self.v=float(q.mean())
        self.gap=self.q-float(np.partition(q,-2)[-2])

    def on_frame(self,f,a,b,r):
        n=b[17]
        if n:
            c=self.groups[self.stage,group(n)]
            c["frames"]+=1
            c["movement"]+=abs(r[28]-b[28])
            if n>r[17]:
                c["kills"]+=1
                c["kill_frames"]+=f-self.start
                if n==1 and self.stage==1:
                    self.last_time=f-self.start
            if b[85]==246 and r[85] in (85,127):
                self.launch[f]=self.stage,self.direction,b[28]
        if n!=r[17]:
            self.start=f
            if not n:
                self.stage+=1
                self.direction=0
            self.timeline.append([f,self.stage,r[17]])
        elif b[18:24]!=r[18:24]:
            x=self.obs.copy()
            y=self.obs.copy()
            x[-128:]=np.asarray(b,np.float32)/255
            y[-128:]=np.asarray(r,np.float32)/255
            self.changes.append(change(self.net,x,y,"frame",f,b,r,self.off))

    def finish(self,shots,labels,d):
        for shot in shots:
            n=shot["remaining"]
            if not n:
                continue
            stage,direction,x=self.launch[shot["frame"]]
            c=self.groups[stage,group(n)]
            c["shots"]+=1
            c[f"dir{direction}"]+=1
            c[f"pos{direction}"]+=x
            if shot["result"]=="hit":
                c["hits"]+=1
                c["delay"]+=shot["delay"]
        for e in self.changes:
            s=next((s for s in shots if s["frame"]>e["frame"]),None)
            e.update(post=int(s is not None),post_hit=int(bool(s and s["result"]=="hit")))
        for frame,tag,hit,_ in labels:
            if not hit:
                continue
            _,stage,n=next((x for x in reversed(self.timeline) if x[0]<=hit),(0,1,36))
            if n:
                self.groups[stage,group(n)]["hit_candidate"]+=1
        if d["ground"]:
            n=self.timeline[-1][-1] if self.timeline else 36
            if n:
                self.groups[self.stage,group(n)]["ground"]+=1
        rows=[dict(stage=s,remaining=k,clear=int(self.g["clears"]>=s),**c)
              for (s,k),c in self.groups.items()]
        late=[r for r in rows if r["stage"]==1 and "-" not in r["remaining"]]
        return dict(detail=dict(groups=rows,events=self.changes),late_shots=sum(c.get("shots",0) for c in late),
                    late_hits=sum(c.get("hits",0) for c in late),outward=self.outward,edge=self.edge,
                    same_action=self.longest,last_frames=self.last_time,
                    rebase=next((e["frame"] for e in self.changes if e["scope"]=="frame" and e["same"]),None))
