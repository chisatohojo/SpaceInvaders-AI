"""Read completed results. O1 evaluations are immutable inputs."""
from collections import Counter
from statistics import mean, median, pstdev
from phase1.episodes import replay
from phase20 import common as old
from phase20.analysis import METRICS, collect, representatives, table
from phase20.common import STEPS, MARKS, read, save
from phase20.evaluate import episode, save_trace
from phase20.plot import graph
from . import RESULT, RUNS

SERIES={"D0-O1":("#176293","7 4"),"D0-O2":("#028477",""),
        "D1-O1":("#8c539a","7 4"),"D1-O2":("#ca490c","")}
THRESHOLDS=(1,5,10,15,18,20,25,27,30,33,34,35,36)
EXTRA=["median","min_score","max_score","speed","kills_per_min","edge","move"]


def describe(row,speed,condition):
    row.update(condition=condition,speed=speed,edge=row["left_edge"]+row["right_edge"],
               move=row["left_move"]+row["right_move"],kills_per_min=row["kills"]*60/row["seconds"])


def reach(rows,condition,role):
    assert len(rows)==300
    counts={k:sum(g["kills"]>=k for g in rows) for k in THRESHOLDS}
    assert counts[36]==sum(g["clears"]>=1 for g in rows)
    def record(start,end):
        n=counts[start] if start else len(rows)
        return dict(condition=condition,role=role,start=start,end=end,n=n,count=counts[end],
                    rate=counts[end]/n if n else None)
    return [record(0,k) for k in THRESHOLDS]+[record(k,30 if k==18 else 36) for k in (18,30,33,35)]


def aggregate(models,games):
    groups,thresholds=[],[]
    for role in ("Final","Best"):
        for kind in "SL":
            for cond in SERIES:
                part=[m for m in models if (m["role"],m["kind"],m["condition"])==(role,kind,cond)]
                steps={m["run"]:m["step"] for m in part}
                rows=[g for g in games if g["kind"]==kind and steps.get(g["run"])==g["step"]]
                assert len(part)==3 and len(rows)==(300 if kind=="S" else 90)
                if kind=="S":
                    thresholds.extend(reach(rows,cond,role))
                scores=[g["score"] for g in rows]
                out=dict(condition=cond,role=role,kind=kind,n=len(rows))
                for key in METRICS+EXTRA:
                    values=[m[key] for m in part]
                    out[key]=mean(values)
                    out[key+"_seed_sd"]=pstdev(values)
                out.update(median=median(scores),std_game=pstdev(scores),min_score=min(scores),
                           max_score=max(scores))
                for i in (1,2,3):
                    out[f"n_clear{i}"]=sum(g["clears"]>=i for g in rows)
                out.update(n_perfect=sum(g["perfect_first"] for g in rows),
                           **{reason:sum(g["reason"]==reason for g in rows)
                              for reason in ("game_over","stage_goal","time_limit")})
                groups.append(out)
    return groups,thresholds


def paired(models):
    index={(m["run"],m["role"],m["kind"]):m for m in models}
    rows=[]
    for new in models:
        run=new["run"]
        if run not in RUNS:
            continue
        base=run.replace("-O2-","-")
        assert old.RUNS[base]==RUNS[run]
        ref=index[base,new["role"],new["kind"]]
        for k in METRICS+EXTRA:
            diff=new[k]-ref[k]
            rows.append(dict(run=run,seed=RUNS[run],role=new["role"],kind=new["kind"],
                             step_o1=ref["step"],step_o2=new["step"],metric=k,
                             o1=ref[k],o2=new[k],delta=diff,
                             relative_pct=100*diff/ref[k] if ref[k] else None))
    return rows


def learning(curves):
    average,stability=[],[]
    for cond in SERIES:
        subset=[r for r in curves if r["condition"]==cond]
        for step in MARKS:
            part=[r for r in subset if r["step"]==step]
            assert len(part)==3
            row=dict(run=cond,step=step)
            for key in METRICS+["edge","move","kills_per_min","train_q","loss"]:
                vals=[r[key] for r in part if r[key] is not None]
                row[key]=mean(vals) if vals else None
                row[key+"_sd"]=pstdev(vals) if vals else None
            average.append(row)
        for run in sorted({r["run"] for r in subset}):
            part=[r for r in subset if r["run"]==run]
            late=[r["mean_score"] for r in part if r["step"]>=700000]
            sustained=next((r["step"] for i,r in enumerate(part[:-1])
                            if r["step"]>10000 and r["fire"]>=.8 and part[i+1]["fire"]>=.8),None)
            area=sum((b["step"]-a["step"])*(a["mean_score"]+b["mean_score"])/2
                     for a,b in zip(part,part[1:]))/STEPS
            stability.append(dict(run=run,condition=cond,first_fire80_twice=sustained,
                                  score_auc_per_step=area,late_mean=mean(late),late_sd=pstdev(late),
                                  late_min=min(late),late_max=max(late),peak=max(r["mean_score"] for r in part),
                                  last=late[-1],late_peak_minus_last=max(late)-late[-1]))
    return average,stability


def plots(avg,thresholds):
    for filename,title,panels in [
        ("learning","検証スコアと撃破効率",[("mean_score","平均スコア",False),
         ("kills","撃破数",False),("kills_per_min","1分あたり撃破数",False),
         ("mean_score_sd","学習seed間の平均スコア標準偏差",False)]),
        ("actions","行動の推移",[("fire","射撃指示率",True),("move","左右移動指示率",True),
         ("left_edge","左端滞在率",True),("right_edge","右端滞在率",True)]),
        ("values","価値推定と実測収益",[("train_q","学習バッチの選択行動Q値",False),
         ("q","検証時の最大Q値",False),("mc","検証時の実測割引収益",False),
         ("gap","検証時の最大Q値 − 実測割引収益",False)])]:
        graph(RESULT/(filename+".svg"),avg,title+"　／　3学習seed平均、横軸は学習手数",panels,SERIES)
    rows=[dict(run=r["condition"],step=r["end"],rate=r["rate"])
          for r in thresholds if r["role"]=="Final" and not r["start"]]
    graph(RESULT/"reach.svg",rows,"評価S　／　100万手、各条件300試合",
          [("rate","累積撃破数への到達率　横軸は撃破数",True)],SERIES,{k:str(k) for k in THRESHOLDS})


def traces(games):
    refs=representatives(RUNS,games,RESULT,"O2")
    for run in RUNS:
        paths=sorted((RESULT/run/"replays").glob("*.json"))
        assert len(paths)==5
        for p in paths:
            assert read(p)["config"]["observation"]=="O2"
            replay(p)
    # Hold the game seed and training seed fixed across observations for a Final pair.
    rec=refs["final_highest"]
    run=rec["run"].replace("-O2-","-")
    model=old.RESULT/run/f"{STEPS:07d}.npz"
    row=episode((model,STEPS,rec["kind"],rec["seed"]))
    original=next(g for g in read(old.RESULT/run/"games.json") if
                  (g["kind"],g["step"],g["seed"])==(row["kind"],STEPS,row["seed"]))
    assert original=={k:v for k,v in row.items() if k!="moves"}
    save_trace(RESULT/"paired"/"o1.json",row,run,model)


def main():
    models,curves,timing,games=[],[],[],[]
    for obs,runs,root in [("O1",old.RUNS,old.RESULT),("O2",RUNS,RESULT)]:
        a,b,t,g=collect(runs,root,obs)
        speeds={r["run"]:r["speed"] for r in t}
        for r in a+b:
            describe(r,speeds[r["run"]],r["run"][:2]+"-"+obs)
        models.extend(a)
        curves.extend(b)
        timing.extend(t)
        games.extend(g)
    groups,thresholds=aggregate(models,games)
    avg,stability=learning(curves)
    for label,data in [("models",models),("curves",curves),("timing",timing),("groups",groups),
                       ("reach",thresholds),("paired",paired(models)),("average",avg),("stability",stability)]:
        table(label,data,RESULT)
    fresh=[g for g in games if g["run"] in RUNS]
    save(RESULT/"summary.json",dict(groups=groups,models=models,timing=timing,reach=thresholds,
         stability=stability,average=avg,endings_o2=Counter(r["reason"] for r in fresh)))
    plots(avg,thresholds)
    traces(fresh)
    print(len(models),len(curves),len(fresh))


if __name__=="__main__":
    main()
