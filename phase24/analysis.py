"""Pool Phase 2.3 L0 once and Phase 2.4 G1/G2, keeping training seeds paired."""
from collections import Counter
from statistics import mean,pstdev

from phase20.analysis import table,collect,representatives
from phase20.common import read,save,STEPS,MARKS
from phase20.evaluate import gamma_of,loss_of,episode,save_trace
from phase20.plot import graph
from phase23.analysis import aggregate,learning,diagnostics
from phase23.plots import plots,SERIES
from . import WORK,RESULT,ALL,GAMMAS,INDEPENDENT,folder,discount
from .shots import describe

LABELS={r:r.split("-")[1] for r in ALL}
PALETTE=dict(zip(GAMMAS,SERIES.values()))


def export(name,rows):
    keys=dict.fromkeys(k for row in rows for k in row)
    table(name,[dict(keys,**row) for row in rows],RESULT)


def shooting():
    games=read(WORK/"shots.json")
    export("frame_checks",[g for g,s in games])
    stats,by_enemy,durations,decay=[],[],[],[]
    for ds in ("formal","independent"):
        for kind in "SL":
            for label in [*ALL,*GAMMAS]:
                part=[(g,ss) for g,ss in games if g["dataset"]==ds and g["kind"]==kind
                      and label in (g["run"],LABELS[g["run"]])]
                key=dict(dataset=ds,kind=kind,run=label)
                stats.append(dict(**key,**describe(part)))
                if label in ALL:
                    continue
                shots=[s for g,ss in part for s in ss]
                for i in range(37):
                    subset=[s for s in shots if s["remaining"]==i]
                    n=len(subset)
                    hits=sum(s["result"]=="hit" for s in subset)
                    by_enemy.append(dict(**key,step=i,n=n,hits=hits,accuracy=hits/n if n else None))
                for field,result in [("command",None),("interval",None),("delay","wall"),("delay","hit"),("lag","hit")]:
                    freq=Counter(s[field] for s in shots if (not result or s["result"]==result) and s[field]!=None)
                    for t,n in sorted(freq.items()):
                        durations.append(dict(**key,event=result or "launch",unit=field,step=t,count=n,rate=n/freq.total()))
                        if field=="lag":
                            decay.append(dict(**key,step=t,count=n,**{k:v**t for k,v in GAMMAS.items()}))
    for name,data in [("shooting",stats),("accuracy",by_enemy),("durations",durations),("decay",decay)]:
        export(name,data)
    def focus(r):
        return r["dataset"]=="independent" and r["kind"]=="L"
    graph(RESULT/"accuracy.svg",[r for r in by_enemy if focus(r) and r["step"]],"独立L　発射時の残敵数別　／　分母は発射候補数",
          [("accuracy","編隊への命中率（推定）",True)],PALETTE,{i:str(i) for i in [1,*range(3,37,3)]})
    arrivals=[r for r in durations if focus(r) and r["unit"]=="delay" and r["event"]=="hit"]
    graph(RESULT/"flight.svg",arrivals,"独立L　発射から撃破までの時間分布　／　フレーム数（60 fps）",
          [("rate","各時間の撃破件数 ÷ 全対応撃破件数",False)],PALETTE,{i:str(i) for i in range(0,91,10)})
    points=[dict(run=k,step=t,factor=v**t) for k,v in GAMMAS.items()
            for t in sorted({r["step"] for r in decay if focus(r)})]
    graph(RESULT/"discount.svg",points,"独立L　観測された発射〜撃破の意思決定差 d と報酬の残存率",
          [("factor","γの d 乗",True)],PALETTE,{i:str(i) for i in range(0,23,2)})
    return stats


def differences(models):
    rows=[]
    for ds,role in [("formal","Final"),("independent","Final"),("formal","Best")]:
        for kind in "SL":
            group={r["run"]:r for r in models if (r["dataset"],r["role"],r["kind"])==(ds,role,kind)}
            for k in ("mean_score","median","max_score","kills","seconds","stage","clear1","clear2","clear3",
                      "perfect_first","fire","left_move","right_move","move","edge","kills_per_min","events",
                      "nearby","ground","accuracy"):
                if k not in next(iter(group.values())):
                    continue
                vals={label:[group[f"D1-{label}-S{i}"][k] for i in range(1,4)] for label in GAMMAS}
                for label,x in vals.items():
                    diff=[a-b for a,b in zip(x,vals["G0"])]
                    rows.append(dict(dataset=ds,role=role,kind=kind,condition=label,metric=k,
                        mean=mean(x),sd=pstdev(x),diff_mean=mean(diff),diff_sd=pstdev(diff),
                        **{f"S{i+1}":v for i,v in enumerate(x)},**{f"diff_S{i+1}":v for i,v in enumerate(diff)}))
    return rows


def report(progress=None):
    timing,official=[],[]
    for run in ALL:
        directory=folder(run)
        _,_,times,games=collect([directory.name],directory.parent,"O1",{directory.name:"R0"})
        for mark in MARKS:
            path=directory/f"{mark:07d}.npz"
            assert gamma_of(path)==discount(run) and loss_of(path)=="L0"
        assert all(g["loss_id"]=="L0" and g.get("gamma",GAMMAS["G0"])==discount(run) for g in games)
        timing.append(dict(times[0],run=run,gamma=discount(run)))
        official.extend(dict(g,run=run) for g in games)
    td,hist,risk=diagnostics(ALL,LABELS,folder,export)
    shots=shooting()
    if progress:
        progress.tick(1)
    independent=read(RESULT/"independent.json")
    matched=read(RESULT/"matched.json")
    models,groups,thresholds,values=aggregate(ALL,official,independent,matched,LABELS,INDEPENDENT,folder)
    stable,curve,avg=learning(ALL,official,models,LABELS,folder)
    plots(groups,avg,hist,thresholds,RESULT,PALETTE)
    for r in [*models,*groups,*thresholds,*values,*stable,*curve]:
        label=r.pop("loss_id")
        r.update(condition=label,gamma=GAMMAS[label])
    for r in values+avg+curve:
        r.update(nmae=r["mae"]/r["mc"] if r["mc"] else None,nrmse=r["rmse"]/r["mc"] if r["mc"] else None)
    for r in models+groups:
        name=r.get("run",r["condition"])
        r.update(move=r["left_move"]+r["right_move"],edge=r["left_edge"]+r["right_edge"])
        data=independent if r["dataset"]=="independent" else official
        sub=[g for g in data if g["kind"]==r["kind"] and name in (g["run"],LABELS[g["run"]])
             and g["step"]==(STEPS if r["role"]=="Final" else read(folder(g["run"])/"selection.json")["best"])]
        assert len(sub)==r["n"]
        r["events"]=mean(g["events"] for g in sub)
        if r["role"]=="Final":
            check=next(t for t in shots if (t["dataset"],t["kind"],t["run"])==(r["dataset"],r["kind"],name))
            r.update(**{k:check[k] for k in ("nearby","ground","accuracy")})
    paired=differences(models)
    for name,rows in (("models",models),("groups",groups),("values",values),("timing",timing),("td",td),
                      ("curves",curve),("average",avg),("stability",stable),("reach",thresholds),("paired",paired)):
        export(name,rows)
    if progress:
        progress.tick(2)
    refs=representatives(ALL,official,RESULT,"O1",dict.fromkeys(ALL,"R0"),folder)
    def replay(name,run,g,model=None):
        if model:
            source=episode((model,g["step"],g["kind"],g["seed"]))
            assert (source["counts"],source["score"])==(g["counts"],g["score"])
        else:
            source=g
        save_trace(RESULT/"replays"/(name+".json"),source,run,model)
        refs[name]=dict(run=run,kind=g.get("kind","train"),
                        **{k:g[k] for k in ("step","seed","score","kills","seconds","stage","clears")})
    for label in GAMMAS:
        run=next(r for r in ALL if LABELS[r]==label)
        replay(label+"_first1",run,read(folder(run)/"records.json")["clear1"])
    for key in ("score","kills","seconds"):
        g=max(independent,key=lambda g:g[key])
        replay("independent_"+key,g["run"],g,folder(g["run"])/"1000000.npz")
    save(RESULT/"representatives.json",refs)
    if progress:
        progress.tick(3)
    for run in ALL:
        path=folder(run)/"1000000.npz"
        row=episode((path,STEPS,"L",31000000))
        save_trace(RESULT/"paired"/(run+".json"),row,run,path)
    save(RESULT/"summary.json",dict(groups=groups,models=models,values=values,timing=timing,td=td,
         reach=thresholds,stability=stable,average=avg,risk=risk,representatives=refs,shooting=shots,paired=paired))
    if progress:
        progress.tick(4)


if __name__=="__main__":
    report()
