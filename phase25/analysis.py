"""Factorial comparison. Training seeds, not individual games, are the replicates."""
from collections import Counter
from statistics import mean,pstdev
import numpy as np

from phase20.analysis import table,collect,representatives
from phase20.common import read,save,STEPS,MARKS
from phase20.evaluate import gamma_of,loss_of,temporal_of,episode,save_trace
from phase20.plot import graph
from phase23.analysis import aggregate,learning,diagnostics
from phase23.plots import plots
from phase24.shots import describe
from . import WORK,RESULT,ALL,RUNS,CONDITIONS,INDEPENDENT,folder,discount,condition,config

LABELS={r:condition(r) for r in ALL}
PALETTE=dict(zip(CONDITIONS,[("#315d9c","6 4"),("#007b64",""),("#c04613",""),("#803ea4","3 2")]))
RANGES=[(19,36),(7,18),(1,6)]


def export(name,rows):
    keys=dict.fromkeys(k for row in rows for k in row)
    table(name,[dict(keys,**row) for row in rows],RESULT)


def audit_runs():
    timing,official=[],[]
    for run in ALL:
        d=folder(run)
        dims=CONDITIONS[condition(run)]
        _,_,times,games=collect([d.name],d.parent,"O1",{d.name:"R0"},dims[0])
        for mark in MARKS:
            path=d/f"{mark:07d}.npz"
            assert gamma_of(path)==discount(run) and loss_of(path)=="L0" and temporal_of(path)==dims
            if mark<=10000 and run.startswith("T1-N1"):
                ref=folder(run.replace("N1","N0"))/path.name
                with np.load(ref) as a,np.load(path) as b:
                    assert all(np.array_equal(a[k],b[k]) for k in a if k.endswith((".weight",".bias")))
        assert all(g["loss_id"]=="L0" and (g.get("history_length",1),g.get("n_step",1))==dims for g in games)
        done=read(d/"done.json")
        if run in RUNS:
            assert done["confirmed"]+done["pending"]==STEPS and done["pending"]<=16*(dims[1]-1)
            assert all(h["step"]==h["confirmed"]+h["pending"] and
                       h["updates"]==(h["step"]-10000)//4 for h in read(d/"history.json"))
        timing.append(dict(times[0],run=run,history_length=dims[0],n_step=dims[1],
                           parameters=config(*dims)["parameters"],confirmed=done.get("confirmed",STEPS),
                           pending=done.get("pending",0)))
        official.extend(dict(g,run=run) for g in games)
    return timing,official


def shooting():
    games=read(WORK/"shots.json")
    assert len(games)==3960
    export("frame_checks",[g for g,s in games])
    stats,bins,delays=[],[],[]
    for ds in ("formal","independent"):
        for kind in "SL":
            for label in [*ALL,*CONDITIONS]:
                part=[(g,ss) for g,ss in games if g["dataset"]==ds and g["kind"]==kind
                      and label in (g["run"],LABELS[g["run"]])]
                key=dict(dataset=ds,kind=kind,run=label)
                info={k:v for k,v in describe(part).items() if not k.endswith("_retained")}
                stats.append(dict(**key,**info))
                shots=[s for g,ss in part for s in ss]
                for i,(low,high) in enumerate(RANGES):
                    subset=[s for s in shots if low<=s["remaining"]<=high]
                    n=len(subset)
                    counts=Counter(s["result"] for s in subset)
                    out=dict(**key,step=i,low=low,high=high,launches=n)
                    for event in ("hit","wall","miss","bonus","unknown"):
                        out[event]=counts[event]
                        out[event+"_rate"]=counts[event]/n if n else None
                    bins.append(out)
                freq=Counter(s["delay"] for s in shots if s["result"]=="hit")
                delays.extend(dict(**key,step=t,count=n,rate=n/freq.total()) for t,n in sorted(freq.items()))
    for name,data in [("shooting",stats),("accuracy",bins),("flight",delays)]:
        export(name,data)
    def focus(rows):
        return [r for r in rows if r["dataset"]=="independent" and r["kind"]=="L" and r["run"] in CONDITIONS]
    graph(RESULT/"accuracy.svg",focus(bins),"独立L　残敵数別の発射結果（推定）",
          [("hit_rate","編隊への命中率",True),("miss_rate","空振り率",True),("wall_rate","壁接触率",True)],
          PALETTE,{0:"36〜19体",1:"18〜7体",2:"6〜1体"})
    graph(RESULT/"flight.svg",focus(delays),"独立L　発射から撃破までのフレーム数（60 fps）",
          [("rate","各時間の件数 ÷ 対応撃破件数",False)],PALETTE,{i:str(i) for i in range(0,91,10)})
    return stats,bins


def contrasts(models):
    out=[]
    for ds,role in [("formal","Final"),("independent","Final"),("formal","Best")]:
        for kind in "SL":
            group={r["run"]:r for r in models if (r["dataset"],r["role"],r["kind"])==(ds,role,kind)}
            for k in ("mean_score","kills","seconds","clear1","fire","edge","kills_per_min","accuracy","kill_frames"):
                if k not in next(iter(group.values())):
                    continue
                a,b,c,d=[np.array([group[f"{label}-S{i}"][k] for i in (1,2,3)]) for label in CONDITIONS]
                for name,delta in [("N_at_T0",b-a),("T_at_N0",c-a),("both",d-a),("N_at_T1",d-c),
                                   ("T_at_N1",d-b),("interaction",(d-c)-(b-a)),
                                   ("T_main",((c-a)+(d-b))/2),("N_main",((b-a)+(d-c))/2)]:
                    out.append(dict(dataset=ds,role=role,kind=kind,contrast=name,metric=k,
                                    S1=float(delta[0]),S2=float(delta[1]),S3=float(delta[2]),
                                    mean=float(delta.mean()),sd=float(delta.std())))
    export("contrasts",out)
    data=[dict(run=r["kind"],step=i,value=r["mean"]) for i,name in enumerate(
          ["N_at_T0","T_at_N0","both","N_at_T1","T_at_N1","interaction"]) for r in out
          if r["dataset"]=="independent" and r["metric"]=="mean_score" and r["contrast"]==name]
    graph(RESULT/"effects.svg",data,"独立評価の得点差　／　3組の対応差平均",
          [("value","後者の条件を加えたときの差（点）",False)],{"S":("#315d9c",""),"L":("#007b64","")},
          dict(enumerate(["T0で3手化","N0で履歴追加","両方","T1で3手化","N1で履歴追加","交互作用"])))
    return out


def replays(official,independent):
    refs=representatives(ALL,official,RESULT,"O1",dict.fromkeys(ALL,"R0"),folder)
    def replay(name,run,g,model=None):
        source=g
        if model:
            source=episode((model,g["step"],g["kind"],g["seed"]))
            assert (source["counts"],source["score"])==(g["counts"],g["score"])
        save_trace(RESULT/"replays"/(name+".json"),source,run,model)
        refs[name]=dict(run=run,kind=g.get("kind","train"),
                        **{k:g[k] for k in ("step","seed","score","kills","seconds","stage","clears")})
    for run in ALL:
        path=folder(run)/"1000000.npz"
        row=episode((path,STEPS,"L",31000000))
        save_trace(RESULT/"paired"/(run+".json"),row,run,path)
        for i in (1,2,3):
            name=f"{condition(run)}_first{i}"
            record=read(folder(run)/"records.json").get("clear"+str(i))
            if name not in refs and record:
                replay(name,run,record)
    training=[dict(g,run=r) for r in RUNS for g in read(folder(r)/"episodes.json")]
    for key in ("score","kills","seconds"):
        peak=max(training,key=lambda g:g[key])
        run=peak["run"]
        record=next((g for g in read(folder(run)/"records.json").values() if g["seed"]==peak["seed"]),None)
        if record:
            replay("training_"+key,run,record)
        g=max(independent,key=lambda g:g[key])
        replay("independent_"+key,g["run"],g,folder(g["run"])/"1000000.npz")
    save(RESULT/"representatives.json",refs)
    return refs


def report(progress=None):
    timing,official=audit_runs()
    td,hist,risk=diagnostics(ALL,LABELS,folder,export)
    if progress:
        progress.tick(1)
    independent=read(RESULT/"independent.json")
    matched=read(RESULT/"matched.json")
    models,groups,thresholds,values=aggregate(ALL,official,independent,matched,LABELS,INDEPENDENT,folder)
    stable,curve,avg=learning(ALL,official,models,LABELS,folder)
    plots(groups,avg,hist,thresholds,RESULT,PALETTE)
    shots,bins=shooting()
    if progress:
        progress.tick(2)
    for r in [*models,*groups,*thresholds,*values,*stable,*curve]:
        label=r.pop("loss_id")
        length,horizon=CONDITIONS[label]
        r.update(condition=label,history_length=length,n_step=horizon)
    for r in values+avg+curve:
        r.update(nmae=r["mae"]/r["mc"] if r["mc"] else None,nrmse=r["rmse"]/r["mc"] if r["mc"] else None)
    for r in models+groups:
        name=r.get("run",r["condition"])
        r.update(move=r["left_move"]+r["right_move"],edge=r["left_edge"]+r["right_edge"])
        if r["role"]=="Final":
            check=next(t for t in shots if (t["dataset"],t["kind"],t["run"])==(r["dataset"],r["kind"],name))
            r.update(**{k:check[k] for k in ("nearby","ground","accuracy","kill_frames","launches","hit")})
    paired=contrasts(models)
    for name,rows in (("models",models),("groups",groups),("values",values),("timing",timing),("td",td),
                      ("curves",curve),("average",avg),("stability",stable),("reach",thresholds)):
        export(name,rows)
    if progress:
        progress.tick(3)
    refs=replays(official,independent)
    save(RESULT/"summary.json",dict(groups=groups,models=models,values=values,timing=timing,td=td,
         reach=thresholds,stability=stable,average=avg,risk=risk,representatives=refs,
         shooting=shots,accuracy=bins,paired=paired))
    if progress:
        progress.tick(4)


if __name__=="__main__":
    report()
