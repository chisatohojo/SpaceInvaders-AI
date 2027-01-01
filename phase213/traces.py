"""Select examples only after statistics are frozen. Keep exploration traces weight-free."""
from phase20.common import read,save
from phase20.evaluate import save_trace
from phase27.traces import training
from . import RUNS,ALL,COST,WORK,RESULT,LIMIT,MILLIONS,model,reward,cost,condition
from .evaluate import STAGES,preserve


def generate(p,review):
    p.stage(STAGES-1,STAGES,"代表例","成長過程と追跡試合の抽出",len(ALL))
    selected={}
    matched={}
    for i,run in enumerate(ALL,1):
        rows=read(RESULT/run/"games.json")
        moves=read(WORK/run/"moves.json")
        best=read(RESULT/run/"selection.json")["best"]
        for g,m in zip(rows,moves,strict=True):
            g["moves"]=m
            ds=g["dataset"]
            if ds=="validation" and g["seed"]==20000000 and g["step"] in (0,10000,100000,500000,*MILLIONS,best):
                selected[f"{run}_{g['step']:07d}"]=g
            if ds=="plus" and g["step"]==best and run.endswith("S1"):
                matched.setdefault(g["seed"],{})[condition(run)]=g
            if ds=="plus":
                if g["kills"]==35:
                    selected.setdefault(condition(run)+"_last_failed",g)
                if g["clears"]:
                    selected.setdefault(condition(run)+"_cleared",g)
            if ds=="follow" and g["clears"]>=2:
                selected[f"wave2_{run}_{g['step']}_{g['seed']}"]=g
            if ds=="follow":
                old=selected.get("follow_deepest")
                rank=lambda x:(x["kills"],x["score"],x["seconds"])
                if not old or rank(g)>rank(old):
                    selected["follow_deepest"]=g
            for metric,k in (("highest","score"),("kills","kills"),("longest","seconds")):
                for prefix in (ds,"new_"+ds if run in RUNS else "control_"+ds):
                    name=prefix+"_"+metric
                    if name not in selected or g[k]>selected[name][k]:
                        selected[name]=g
        p.tick(i)
    seed=max(matched,key=lambda s:sum(g["kills"] for g in matched[s].values()))
    for name in COST:
        selected["matched_"+name]=matched[seed][name]
    for g in training(RUNS,WORK,RESULT):
        g.update(reward=reward(g["run"]),life_penalty=cost(g["run"]))
        for label,k in (("train_highest","score"),("train_kills","kills"),("train_longest","seconds")):
            if label not in selected or g[k]>selected[label][k]:
                selected[label]=g
    refs={}
    p.stage(STAGES-1,STAGES,"リプレイ","保存・ALEで再生照合",len(selected))
    for i,(name,g) in enumerate(selected.items(),1):
        run=g["run"]
        path=RESULT/"replays"/(name+".json")
        net=None if g["dataset"]=="train" else model(run,g["step"])
        temp=WORK/"replays"/path.name
        save_trace(temp,g,run,net)
        preserve(path,read(temp),review)
        refs[name]={k:g.get(k) for k in ("dataset","kind","run","step","seed","score","kills","stage",
                                        "seconds","clears","cleared_at","life_penalty","reward_sum","actions_sha256")}
        p.tick(i)
    for name in COST:
        for k in ("_last_failed","_cleared"):
            refs.setdefault(name+k,None)
    preserve(RESULT/"representatives.json",refs,review)
    if "follow_deepest" in selected:
        g=selected["follow_deepest"]
        preserve(RESULT/"deepest.json",{k:v for k,v in g.items() if k!="moves"},review)
