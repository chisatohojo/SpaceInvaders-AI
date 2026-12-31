from phase20.common import read,save
from phase20.evaluate import save_trace
from phase27.traces import training,perfect
from . import RESULT,WORK,RUNS,ALL,MILLIONS,model


def traces(p,stability,review):
    todo={}
    refs={}
    games=list(training(RUNS,WORK,RESULT))
    evaluated=[]
    for run in ALL:
        rows=read(RESULT/run/"games.json")
        moves=read(WORK/run/"moves.json")
        points={}
        for g,m in zip(rows,moves,strict=True):
            g["moves"]=m
            if g["kind"]!="V":
                evaluated.append(g)
            if g["kind"]=="V" and g["seed"]==20000000:
                points[g["step"]]=g
            if run in RUNS:
                games.append(g)
        r=next(x for x in stability if x["run"]==run)
        for s in (0,100000,500000,*MILLIONS):
            todo[f"{run}-{s:07d}"]=points[s]
        for name in ("best_step","before","after","rebound","recovered"):
            key=run+"-"+name
            if r[name] is None:
                refs[key]=None
            else:
                todo[key]=points[r[name]]
    from .evaluate import play
    for code,peak in read(RESULT/"edge_peaks.json").items():
        x=play(tuple(peak[k] for k in ("run","dataset","step","kind","seed")))
        assert x["actions_sha256"]==peak["sha256"]
        todo[code+"_long_edge"]=x
        part=[g for g in evaluated if g["run"][3:5]==code]
        todo[code+"_highest"]=max(part,key=lambda g:g["score"])
        todo[code+"_kills"]=max(part,key=lambda g:g["kills"])
        for name,check in [("last_failed",lambda g:g["kills"]==35),
                           ("cleared",lambda g:g["clears"]>=1),("perfect",lambda g:g["perfect_first"]),
                           ("second",lambda g:g["clears"]>=2)]:
            match=next((g for g in part if check(g)),None)
            if match:
                todo[code+"_"+name]=match
            else:
                refs[code+"_"+name]=None
    for ds in ("train","formal","independent","validation"):
        part=[g for g in games if g["dataset"]==ds]
        todo[ds+"_highest"]=max(part,key=lambda g:g["score"])
        todo[ds+"_kills"]=max(part,key=lambda g:g["kills"])
        if ds in ("formal","independent"):
            match=next((g for g in part if g["perfect_first"]),None)
            if match is None:
                refs[ds+"_perfect"]=None
            else:
                todo[ds+"_perfect"]=match
    todo["most_kills"]=max(games,key=lambda g:g["kills"])
    todo["longest"]=max(games,key=lambda g:g["seconds"])
    for name,check in [("perfect",perfect),("first",lambda g:g["clears"]>=1),
                       ("second",lambda g:g["clears"]>=2),("third",lambda g:g["clears"]>=3)]:
        g=next((g for g in games if check(g)),None)
        if g is not None:
            todo[name]=g
        else:
            refs[name]=None
    p.stage(p.units-1,p.units,"照合","リプレイ保存・再生検証",len(todo))
    for i,(name,g) in enumerate(todo.items(),1):
        run=g["run"]
        path=(WORK if review else RESULT)/"replays"/(name+".json")
        net=None if g["dataset"]=="train" else model(run,g["step"])
        save_trace(path,g,run,net)
        if review:
            assert read(path)==read(RESULT/"replays"/path.name)
        refs[name]={k:g[k] for k in ("run","dataset","kind","step","seed","score","kills","clears","seconds")}
        p.tick(i)
    if not review:
        save(RESULT/"representatives.json",refs)
