"""Separate fixed traces from on-policy samples. Aggregate frame counts before dividing."""
from collections import Counter,defaultdict
from statistics import mean,pstdev
import numpy as np
from phase20.common import read
from phase20.evaluate import weights,qvalues,inputs
from phase29.playback import Playback
from . import WORK,RESULT,MARKS,ALL,RUNS,LIMIT,condition,model,folder
from .analysis import div,wilson,avg,ROLES
from .probe import FIXED
from .detail import change
from .evaluate import STAGES


def details(run,bykey,tables,best):
    method=condition(run)
    records=read(WORK/run/"details.json")
    games=[g for g in read(RESULT/run/"games.json") if g["dataset"]!="validation"]
    groups=defaultdict(Counter)
    events=defaultdict(Counter)
    for g,row in zip(games,records,strict=True):
        ds=g["dataset"]
        tag=ds+g["kind"] if ds in ("formal","independent") else ds
        for role in ([g["step"]] if g["step"]!=LIMIT else ["Final"])+(["Best"] if g["step"]==best else []):
            for x in row["groups"]:
                c=groups[tag,role,x["stage"],x["remaining"]]
                c["games"]+=1
                c.update({k:v for k,v in x.items() if k not in ("stage","remaining")})
            for x in row["events"]:
                for n in ("all",x["left"]):
                    c=events[tag,role,x["scope"],x["same"],n]
                    c["events"]+=1
                    c.update({k:v for k,v in x.items() if k not in ("frame","scope","left","same")})
                    c["abs_v"]+=abs(x["v"])
    for (tag,role,stage,n),c in groups.items():
        tables["remaining_counts"].append(dict(method=method,run=run,dataset=tag,role=role,stage=stage,remaining=n,
            **{k:c[k] for k in ("games frames decisions kills kill_frames shots hits movement hit_candidate ground "
            "q v adv gap nearest overlap span sparse sparse_fire aligned_fire delay clear dir-1 dir0 dir1 pos-1 pos0 pos1").split()},
            **{f"x{i}":c[f"x{i}"] for i in range(9)}))
    for (tag,role,scope,same,n),c in events.items():
        tables["changes"].append(dict(method=method,run=run,dataset=tag,role=role,scope=scope,same=same,left=n,
            events=c["events"],post=c["post"],post_hits=c["post_hit"],post_accuracy=div(c["post_hit"],c["post"]),
            **{k:v/c["events"] for k,v in c.items() if k not in ("events","post","post_hit")}))
    previous=None
    updates=read(folder(run)/"updates.json")
    for s in MARKS:
        w=weights(model(run,s))[0][0].astype(float)
        for name,sl in (("ram",slice(0,512)),("extra",slice(512,None))):
            part=w[:,sl]
            if part.size:
                rows=[r for r in updates if last<r["step"]<=s] if previous is not None else []
                tables["columns"].append(dict(run=run,step=s,block=name,maw=float(abs(part).mean()),
                    norm=float(np.linalg.norm(part)),sq_dim=float((part**2).sum(0).mean()),
                    delta=float(np.linalg.norm(part-previous[:,sl])) if previous is not None else None,
                    **{k:avg(r.get(name+"_"+k) for r in rows) for k in ("grad","wx","update")}))
        previous=w
        last=s


def dependencies(tables):
    groups=defaultdict(Counter)
    for r in tables["remaining_counts"]:
        tag=r["method"],r["dataset"],r["role"],r["stage"],r["remaining"]
        for run in (r["run"],"all"):
            groups[tag,run].update({k:v for k,v in list(r.items())[6:]})
    for ((m,d,role,s,n),run),c in groups.items():
        shots=c["shots"]
        steps=c["decisions"]
        lo,hi=wilson(c["hits"],shots)
        tables["remaining"].append(dict(method=m,dataset=d,role=role,run=run,stage=s,remaining=n,
            games=c["games"],stay_s=c["frames"]/60,mean_s=c["frames"]/60/c["games"],
            kills=c["kills"],next_s=div(c["kill_frames"],60*c["kills"]),movement=c["movement"],
            movement_mean=c["movement"]/c["games"],hits=c["hits"],shots=shots,accuracy=div(c["hits"],shots),
            low=lo,high=hi,hit_candidate=c["hit_candidate"],ground=c["ground"],clear=c["clear"],
            clear_rate=c["clear"]/c["games"],flight_s=div(c["delay"],60*c["hits"]),
            sparse_fire=div(c["sparse_fire"],c["sparse"]),aligned_fire=div(c["aligned_fire"],steps-c["sparse"]),
            **{f"launch_x{j}":div(c[f"pos{j}"],c[f"dir{j}"]) for j in (-1,0,1)},
            **{k:div(c[k],steps) for k in ("q","v","adv","gap","nearest","overlap","span")}))
    scores={(r["run"],r["method"],r["role"],r["dataset"]):r for r in tables["scores"]}
    for (run,m,role,d),r in scores.items():
        if d=="ablation":
            normal=scores[run,m,role,"independentL"]
            tables["ablation"].append(dict(method=m,role=role,run=run,
                **{k:r[k]-normal[k] for k in ("score","kills","seconds","accuracy","a0","a1","a2","a3","a4","a5")},
                clear1=(r["clear1"]-normal["clear1"])/r["n"]))
    for r in tables["scores"]:
        if r["run"]=="all":
            subset=[scores[k,r["method"],r["role"],r["dataset"]] for k in ALL
                  if (k,r["method"],r["role"],r["dataset"]) in scores]
            for metric in ("score","kills","seconds","clear1","kpm","accuracy","late_accuracy"):
                v=[x[metric]/(x["n"] if metric=="clear1" else 1) for x in subset if x[metric] is not None]
                tables["variation"].append(dict(method=r["method"],role=r["role"],dataset=r["dataset"],
                    metric=metric,n=len(v),mean=avg(v),sd=pstdev(v) if len(v)>1 else None))


def shared(tables,p):
    p.stage(STAGES-2,STAGES,"固定観測","旧7試合の全判断を各モデルで比較",len(ALL)*2+7)
    observations=[]
    changes=[]
    for i,path in enumerate(FIXED,1):
        t=Playback(path)
        for j,r in enumerate(t.ram):
            if j and r[17]==t.ram[j-1][17] and not np.array_equal(r[18:24],t.ram[j-1][18:24]):
                changes.append((len(observations),4*j,t.ram[j-1].tolist(),r.tolist(),t.seed))
            observations.append(t.layers[j]["x"])
        p.tick(i)
    states=np.stack(observations)
    assert len(states)==10123
    for i,run in enumerate(ALL):
        best=read(RESULT/run/"selection.json")["best"]
        for j,(role,s) in enumerate((("Best",best),("Final",LIMIT))):
            net=weights(model(run,s))
            key=dict(run=run,role=role,step=s)
            q=np.stack([qvalues(net,x) for x in states])
            z=np.stack([qvalues(net,x,True) for x in states]) if run in RUNS else q
            x=inputs(net,states)
            w=net[0][0]
            tables["common"].append(dict(key,n=len(x),q_mae=float(abs(q-z).mean()),q_max=float(abs(q-z).max()),
                 agreement=float((q.argmax(1)==z.argmax(1)).mean()),ram=float(abs(x[:,:512]@w[:,:512].T).mean()),
                 extra=float(abs(x[:,512:]@w[:,512:].T).mean()) if run in RUNS else None))
            for index,f,b,r,seed in changes:
                tables["common_events"].append(dict(key,seed=seed,**change(net,states[index-1],states[index],"decision",f,b,r)))
            p.tick(8+2*i+j)
