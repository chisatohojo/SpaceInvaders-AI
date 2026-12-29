"""Frame-resolved, read-only examination of stage one after kill 30."""
from collections import Counter
from itertools import groupby
import numpy as np
from phase24.shots import diagnose
from phase20.common import read,save
from phase20.analysis import table
from phase29 import RESULT as OLD,WORK as CACHE
from . import RESULT,WORK,ALL,folder,LIMIT


def formation(r):
    return dict(x=r[28],formation_x=r[26],drop=r[16],mask=bytes(r[18:24]).hex(),
                depth=max((r[16]+9*i for i,x in enumerate(r[23:17:-1]) if x),default=-1),
                wall_bits=sum(x.bit_count() for x in r[43:70]),walls=bytes(r[43:70]).hex())


class End:
    start=end=None

    def __init__(self):
        self.states=[]
        self.count=Counter()
        self.path=[]

    def __call__(self,q):
        self.q=q

    def observe(self,r,clears,lives):
        self.lives=lives
        if self.start and not self.end:
            x=r[28]
            near=any(70<=r[j]<=94 and -5<=r[i]-x<=15 for i,j in ((83,81),(84,82)))
            self.states.append((r[17],x,near,self.q))

    def on_frame(self,f,action,prev,r):
        if self.start and not self.end:
            self.count[prev[17]]+=1
            self.path.append(r[28]-prev[28])
            self.final=formation(r)
            if r[17]==0:
                self.end=f
        if not self.start and prev[17]>6 and r[17]==6:
            self.start=f
            self.initial=formation(r)
            self.final=self.initial

    def events(self,losses):
        self.losses=losses


def examine(job):
    source,run,g,m=job
    obs=End()
    d,shots=diagnose((run,source,g,m,folder(run)),obs)
    assert obs.start and bool(obs.end)==bool(g["clears"])
    end=obs.end or round(g["seconds"]*60)
    active=[s for s in shots if obs.start<s["frame"]<=end]
    loss=[l for l in obs.losses if obs.start<l["frame"]<=end]
    hits=[l for l in obs.losses if l["nearby"] and obs.start<l["frame"]-128<=end]
    lives=3-sum(l["lost"] for l in obs.losses if l["frame"]<=obs.start)
    key=dict(source=source,run=run,step=g["step"],kind=g["kind"],seed=g["seed"],clear=int(bool(obs.end)))
    delta=np.array(obs.path)
    out=dict(**key,elapsed=obs.start/60,seconds=(end-obs.start)/60,lives=lives,
             **obs.initial,**{"end_"+k:v for k,v in obs.final.items()},
             lost=sum(l["lost"] for l in loss),hit_candidates=len(hits),
             terminal_hit=int(any(l["terminal"] and l["nearby"] for l in loss)),
             ground=int(not obs.end and d["ground"]),depleted=int(not obs.end and g["lives"]==0),
             **{f"frames{i}":obs.count[i] for i in range(1,7)},
             **{k:int(np.count_nonzero(v)) for k,v in [("dx_left",delta<0),("dx_right",delta>0),("dx_zero",delta==0)]})
    assert sum(obs.count.values())==end-obs.start
    def section(items,ss):
        n=len(items)
        q=np.array([r[3] for r in items],float).reshape(-1,6)
        v=q.mean(1)
        a=q-v[:,None]
        quant=np.percentile(a,[5,50,95]).tolist() if n else [None]*3
        acts=q.argmax(1).tolist()
        count=Counter(acts)
        h=sum(x["result"]=="hit" for x in ss)
        return dict(n=n,launches=len(ss),hits=h,accuracy=h/len(ss) if ss else None,
            near=sum(r[2] for r in items),edge=sum(r[1] in (35,117) for r in items),
            left=count[2]+count[4],right=count[3]+count[5],fire=count[1]+count[4]+count[5],
            modal=max(count.values(),default=0),longest=max((len(list(g)) for _,g in groupby(acts)),default=0),
            gap=float(np.diff(np.sort(q),axis=1)[:,-1].mean()) if n else None,
            v=float(v.mean()) if n else None,adv_sd=float(a.std()) if n else None,
            adv05=quant[0],adv50=quant[1],adv95=quant[2])
    out.update(section(obs.states,active))
    parts=[dict(**key,remaining=i,frames=obs.count[i],
                **section([r for r in obs.states if r[0]==i],[s for s in active if s["remaining"]==i]))
           for i in range(6,0,-1) if obs.count[i]]
    return out,parts


def cases(run,archive=False):
    d=(OLD if archive else RESULT)/run
    rows=read(d/"games.json")
    moves=read((CACHE if archive else WORK)/run/"moves.json",[None]*len(rows))
    for g,m in zip(rows,moves,strict=True):
        if g["kills"]<30 or g["kind"]=="V":
            continue
        if archive and (g["dataset"],g["kind"],g["step"])!=("independent","L",LIMIT):
            continue
        yield ("phase29" if archive else g["dataset"],run,g,m)


def analyze(pool,p,units):
    jobs=list(cases("M1-P1-S3",True))
    assert len(jobs)==62
    for r in ALL:
        jobs.extend(cases(r))
    p.stage(units-3,units,"残敵6体","終盤のフレーム再構成・行動診断",len(jobs))
    data=p.batch(pool,examine,jobs)
    table("endgame",[r for r,parts in data],RESULT)
    table("remaining",[row for _,parts in data for row in parts],RESULT)
    save(RESULT/"endgame.json",[r for r,parts in data])
