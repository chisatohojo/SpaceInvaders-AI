"""Extract exact exploratory trajectories from time-major action logs."""
from phase1.env import Invaders
from phase1.settings import Config
from phase20.common import read,save
from phase20.evaluate import save_trace
from . import RUNS,LIMIT,BASE,MILLIONS,WORK,RESULT,model


def training(runs=RUNS,work=WORK,result=RESULT):
    for run,seed in runs.items():
        data=(work/run/"train.actions").read_bytes()
        if len(data)!=LIMIT:
            raise ValueError("Action log length")
        start=[0]*16
        for g in read(result/run/"episodes.json"):
            lane=(g["seed"]-seed)%16
            end=g["step"]
            yield dict(g,run=run,dataset="train",kind="train",actions=data[start[lane]+lane:end:16])
            start[lane]=end


def perfect(g):
    if not g["clears"]:
        return False
    if "perfect_first" in g:
        return bool(g["perfect_first"])
    env=Invaders(Config())
    try:
        env.reset(seed=g["seed"])
        for a in g["actions"]:
            env.step(a)
            if env.losses:
                return False
            if env.clears:
                return True
    finally:
        env.close()
    return False


def traces(p,groups,stability):
    refs={}
    todo={}
    for r in stability[:-1]:
        run=r["run"]
        for s in (0,100000,500000,*MILLIONS):
            todo[f"{run[-2:]}-{s:07d}"]=groups["validation","V",s,run][0]
        for label in ("peak","trough","recovery"):
            s=r[label+"_step"]
            if label=="recovery" and s==r["trough_step"]:
                refs[f"{run[-2:]}-{label}"]=None
            else:
                todo[f"{run[-2:]}-{label}"]=groups["validation","V",s,run][0]
    games=list(training())
    for ds in ("validation","formal","independent"):
        games.extend(g for key,rows in groups.items() if key[0]==ds for g in rows)
    for ds in ("train","formal","independent","validation"):
        todo[ds+"_highest"]=max((g for g in games if g["dataset"]==ds),key=lambda g:g["score"])
    todo["extension_highest"]=max((g for g in games if g["dataset"]=="train" and g["step"]>BASE),
                                  key=lambda g:g["score"])
    todo["most_kills"]=max(games,key=lambda g:g["kills"])
    todo["longest"]=max(games,key=lambda g:g["seconds"])
    todo["extension_longest"]=max((g for g in games if g["step"]>BASE),key=lambda g:g["seconds"])
    for ds in ("formal","independent"):
        pool=[g for g in games if g["dataset"]==ds]
        todo[ds+"_most_kills"]=max(pool,key=lambda g:g["kills"])
        match=next((g for g in pool if g["perfect_first"]),None)
        if match is None:
            refs[ds+"_perfect"]=None
        else:
            todo[ds+"_perfect"]=match
    for label,criterion in [("perfect",perfect),("second",lambda g:g["clears"]>=2),("third",lambda g:g["clears"]>=3)]:
        for suffix,subset in [("",games),("_extension",(g for g in games if g["step"]>BASE))]:
            key="first_"+label+suffix
            match=next((g for g in subset if criterion(g)),None)
            if match is None:
                refs[key]=None
            else:
                todo[key]=match
    p.stage(p.units-1,p.units,"照合","代表リプレイ保存・再生検証",len(todo))
    for i,(name,g) in enumerate(todo.items(),1):
        run=g["run"]
        path=RESULT/"replays"/(name+".json")
        weights=None if g["dataset"]=="train" else model(run,g["step"])
        save_trace(path,g,run,weights)
        refs[name]={k:g[k] for k in ("run","dataset","kind","step","seed","score","kills","clears","seconds")}
        p.tick(i)
    save(RESULT/"representatives.json",refs)
