"""Single-frame audit. All segmentation and decisions are downstream of the frozen policy."""
from collections import defaultdict
from statistics import mean,median
import numpy as np
from phase20.analysis import table
from phase20.common import read,save
from phase24.shots import diagnose
from . import RESULT,WORK,ALL,folder,LIMIT


class End:
    def __init__(self):
        self.stage=1
        self.parts=[]

    def __call__(self,q):
        self.q=q

    def on_frame(self,f,action,prev,r):
        if prev[17]==0 and r[17]>0:
            self.stage+=1
        if 1<=prev[17]<=6:
            item=self.parts[-1]
            assert item["left"]==prev[17]
            item["frames"]+=1
            item["distance"]+=abs(r[28]-prev[28])
            item["edge"]+=int(prev[28] in (35,117))
            if f%4==1:
                item["values"].append(self.q)
            if r[17]<prev[17]:
                item["success"]=1
        if r[17]!=prev[17] and 1<=r[17]<=6:
            self.parts.append(dict(stage=self.stage,left=r[17],start=f,frames=0,distance=0,edge=0,success=0,values=[]))

    def events(self,losses):
        self.losses=losses


def examine(job):
    run,g,m=job
    obs=End()
    d,shots=diagnose((run,g["dataset"],g,m,folder(run)),obs)
    key=dict(run=run,source=g["dataset"],kind=g["kind"],seed=g["seed"],step=g["step"])
    results=[]
    for part in obs.parts:
        start=part["start"]
        end=start+part["frames"]
        q=np.asarray(part.pop("values"),float).reshape(-1,6)
        v=q.mean(1)
        adv=q-v[:,None]
        a=np.percentile(adv,[5,50,95]).tolist() if len(q) else [None]*3
        launches=[x for x in shots if start<x["frame"]<=end]
        hits=[x for x in obs.losses if x["nearby"] and start<=x["frame"]-128<end]
        results.append(dict(**key,**part,lives=3-sum(x["lost"] for x in obs.losses if x["frame"]<=start),
             launches=len(launches),hits=sum(x["result"]=="hit" for x in launches),
             hit_candidates=len(hits),terminal_hit=sum(int(x["terminal"]) for x in hits),
             ground=int(not part["success"] and d["ground"]),decisions=len(q),
             gap=float(np.diff(np.sort(q),axis=1)[:,-1].mean()) if len(q) else None,
             v=float(v.mean()) if len(q) else None,adv_sd=float(adv.std()) if len(q) else None,
             adv05=a[0],adv50=a[1],adv95=a[2]))
    assert results and results[0]["left"]==6
    return results


def describe(rows):
    groups=defaultdict(list)
    best={r:read(RESULT/r/"selection.json")["best"] for r in ALL}
    for x in rows:
        for role,s in (("Final",LIMIT),("Best",best[x["run"]])):
            if x["step"]!=s:
                continue
            for left in (x["left"],0):
                groups[x["source"],x["kind"],role,x["run"][3:5],min(2,x["stage"]),left].append(x)
    for (ds,k,r,code,stage,left),items in groups.items():
        def total(name):
            return sum(x[name] for x in items)
        def avg(name):
            a=[x[name] for x in items if x[name]!=None]
            return mean(a) if a else None
        start=items if left else [x for x in items if x["left"]==6]
        times=defaultdict(int)
        finished=set()
        for x in items:
            key=x["run"],x["seed"],x["stage"]
            times[key]+=x["frames"]
            if x["success"] and x["left"]==(left or 1):
                finished.add(key)
        assert len(start)==len(times)
        good=[t for i,t in times.items() if i in finished]
        bad=[t for i,t in times.items() if i not in finished]
        yield dict(source=ds,kind=k,role=r,method=code,stage=stage,left=left,n=len(times),success=len(good),
            rate=len(good)/len(times),seconds=mean(times.values())/60,median_s=median(times.values())/60,
            max_s=max(times.values())/60,success_s=mean(good)/60 if good else None,
            failed_s=mean(bad)/60 if bad else None,
            launches=total("launches"),hits=total("hits"),
            accuracy=total("hits")/total("launches") if total("launches") else None,
            distance=total("distance")/len(times),edge=total("edge")/total("frames") if total("frames") else None,
            lives=mean(x["lives"] for x in start),ground=total("ground"),terminal_hit=total("terminal_hit"),
            hit_candidates=total("hit_candidates"),**{a:avg(a) for a in ("gap","v","adv_sd","adv05","adv50","adv95")})


def analyze(pool,p,units):
    jobs=[]
    for run in ALL:
        games=read(RESULT/run/"games.json")
        moves=read(WORK/run/"moves.json")
        jobs.extend((run,g,m) for g,m in zip(games,moves,strict=True) if g["kills"]>=30 and g["kind"]!="V")
        jobs.extend((run,g,g["moves"]) for g in read(WORK/run/"plus_late.json"))
    p.stage(units-4,units,"残敵6体","終盤のフレーム再構成・行動診断",len(jobs))
    rows=[x for part in p.batch(pool,examine,jobs) for x in part]
    table("remaining",rows,RESULT)
    summary=list(describe(rows))
    table("endgame",summary,RESULT)
    save(RESULT/"endgame.json",summary)
