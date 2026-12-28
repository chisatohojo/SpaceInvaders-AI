"""Summaries from stored results. Never choose checkpoints with formal or independent seeds."""
from collections import Counter
from statistics import mean,median,pstdev
import math
import numpy as np

from phase20 import common as old
from phase20.analysis import collect,table,representatives
from phase20.common import read,save,STEPS,MARKS
from phase20.evaluate import summary,episode,save_trace
from phase20.plot import graph
from phase21.analysis import reach
from . import RUNS,RESULT
from .post import REWARDS,MODELS,folder
from .td import EDGES

SERIES={"R0":("#36649a","7 4"),"R1":("#00846d",""),"R3":("#ce4c20","")}
CONDITIONS=["DQN R0",*SERIES]


def condition(run):
    if run.startswith("B"):
        return run
    return "DQN R0" if run.startswith("D0") else REWARDS.get(run,"R0")


def export(name,rows):
    keys=dict.fromkeys(k for r in rows for k in r)
    table(name,[dict(keys,**r) for r in rows],RESULT)


def td_tables():
    blocks,totals,distributions=[],[],[]
    for run in RUNS:
        windows=read(RESULT/run/"td.json")
        assert [w["step"] for w in windows]==list(range(20000,STEPS+1,10000))
        for w in windows:
            assert w["updates"]==2500
            assert w["all"]["n"]==80000==w["scored"]["n"]+w["zero"]["n"]
            assert math.isclose(w["loss"],w["all"]["loss"],rel_tol=1e-5)
            for group in ["all","scored","zero"]:
                row=w[group]
                assert sum(row["histogram"])==row["n"]
                stats={k:v for k,v in row.items() if k!="histogram"}
                batch={k:w[k] for k in ("updates","grad_norm","grad_max","clipped","clip_rate","loss")}
                blocks.append(dict(run=run,reward=REWARDS[run],step=w["step"],group=group,
                                   **stats,**{f"batch_{k}":v for k,v in batch.items()}))
    for name in [*RUNS,"R1","R3"]:
        runs=[r for r in RUNS if name in (r,REWARDS[r])]
        for group in ("all","scored","zero"):
            part=[b for b in blocks if b["run"] in runs and b["group"]==group]
            n=sum(r["n"] for r in part)
            out=dict(name=name,group=group,n=n,linear=sum(r["linear"] for r in part))
            out["linear_rate"]=out["linear"]/n
            for k in ("td","mae","positive","negative","q","target","loss"):
                out[k]=sum(r[k]*r["n"] for r in part)/n
            out.update(maximum=max(r["maximum"] for r in part),
                       window_median_mean=mean(r["median"] for r in part),
                       window_p95_mean=mean(r["p95"] for r in part))
            if group=="all":
                clipped=sum(r["batch_clipped"] for r in part)
                updates=sum(r["batch_updates"] for r in part)
                out.update(updates=updates,clipped=clipped,clip_rate=clipped/updates,
                           grad_mean=mean(r["batch_grad_norm"] for r in part),
                           grad_max=max(r["batch_grad_max"] for r in part))
            totals.append(out)
            if name in SERIES:
                h=np.sum([w[group]["histogram"] for r in runs for w in read(RESULT/r/"td.json")],axis=0)
                assert sum(h)==n
                for i,count in enumerate(h):
                    distributions.append(dict(run=name,group=group,step=i,lower=EDGES[i],
                                              upper=EDGES[i+1] if i+1<len(h) else None,
                                              count=int(count),rate=int(count)/n))
    export("td_windows",blocks)
    export("td_summary",totals)
    export("td_histogram",distributions)
    return totals,distributions


def metrics(rows):
    baseline=rows[0]["run"].startswith("B")
    # The legacy numeric reducer requires a Q column. Baselines have no Q.
    m=summary([dict(r,q=0.) for r in rows] if baseline else rows)
    scored=sum(r["events"] for r in rows)
    score=sum(r["score"] for r in rows)
    m.update(events=scored/len(rows),events_total=scored,points_per_event=score/scored if scored else None,
             kill_points=mean(r["kill_points"] for r in rows),other_points=mean(r["other_points"] for r in rows),
             reward_sum=mean(r["reward_sum"] for r in rows),edge=m["left_edge"]+m["right_edge"],
             kills_per_min=60*m["kills"]/m["seconds"])
    if baseline:
        m["q"]=None
    else:
        factor={"R0":1,"R3":16}.get(rows[0]["reward"])
        m.update(gap=m["q"]-m["mc"],q_raw=m["q"]*factor if factor else None,
                 mc_raw=m["mc"]*factor if factor else None)
    return m


def comparisons(official,independent):
    groups,models,thresholds,points=[],[],[],[]
    for dataset,role,src in [("formal","Final",official),("formal","Best",official),
                             ("independent","Final",independent)]:
        for kind in "SL":
            for cond in sorted({condition(r["run"]) for r in src}):
                baseline=cond.startswith("B")
                if baseline and role=="Best":
                    continue
                data=[r for r in src if condition(r["run"])==cond and r["kind"]==kind]
                selection=[]
                part=[]
                key=dict(dataset=dataset,role=role if not baseline else "Baseline",kind=kind,condition=cond)
                for run in sorted({g["run"] for g in data}):
                    step=0 if baseline else STEPS if role=="Final" else read(folder(run)/"selection.json")["best"]
                    rows=[r for r in data if r["run"]==run and r["step"]==step]
                    seeds=old_seeds(kind) if dataset=="formal" else old.INDEPENDENT[kind]
                    assert sorted(g["seed"] for g in rows)==list(seeds)
                    m=metrics(rows)
                    m.pop("kind")
                    models.append(dict(**key,run=run,**m))
                    selection.extend(rows)
                    part.append(m)
                assert len(part)==(1 if baseline else 3)
                out=dict(**key,n=len(selection))
                scores=[r["score"] for r in selection]
                for k in part[0]:
                    if k not in ("step","n","min_score","max_score","median","std_game","events_total"):
                        out[k]=mean(r[k] for r in part) if part[0][k] is not None else None
                ev=sum(g["events"] for g in selection)
                out.update(median=median(scores),std_game=pstdev(scores),max_score=max(scores),
                           min_score=min(scores),seed_sd=pstdev(r["mean_score"] for r in part) if not baseline else None,
                           events_total=ev,points_per_event=sum(scores)/ev if ev else None,
                           perfect_count=sum(g["perfect_first"] for g in selection),
                           **{f"clear{i}_count":sum(g["clears"]>=i for g in selection) for i in (1,2,3)})
                if not baseline and dataset=="formal":
                    for k in ("post_n","post_linear","post_scored","post_scored_linear"):
                        out[k]=sum(r[k] for r in selection)
                groups.append(out)
                if kind=="S" and not baseline:
                    thresholds.extend(dict(r,dataset=dataset) for r in reach(selection,cond,role))
                if dataset=="formal":
                    counts=Counter()
                    for r in selection:
                        counts.update(r["points"])
                    for label,count in sorted(counts.items()):
                        category,value=label.split("_")
                        points.append(dict(**key,category=category,delta=int(value),count=count))
    export("groups",groups)
    export("models",models)
    export("reach",thresholds)
    export("score_events",points)
    return groups,models,thresholds


def old_seeds(kind):
    from phase1.settings import SEEDS
    return SEEDS[kind]


def stability(models):
    rows=[]
    curves=[]
    for run in MODELS:
        cond=condition(run)
        c=read(folder(run)/"curve.json")
        curves.extend(dict(r,run=run,condition=cond) for r in c)
        best=max(c,key=lambda r:r["mean_score"])
        v={r["step"]:r["mean_score"] for r in c}
        late=[v[k] for k in MARKS if k>=700000]
        area=sum((b-a)*(v[b]+v[a])/2 for a,b in zip(MARKS,MARKS[1:]))
        official={(r["kind"],r["role"]):r["mean_score"] for r in models
                  if r["run"]==run and r["dataset"]=="formal"}
        rows.append(dict(run=run,condition=cond,at10=v[100000],at50=v[500000],at100=v[STEPS],
                         best_step=best["step"],best=best["mean_score"],best_final_gap=best["mean_score"]-v[STEPS],
                         late_sd=pstdev(late),late_mean=mean(late),late_range=max(late)-min(late),
                         auc=area,normalized_auc=area/STEPS,
                         first_over285=next((k for k in MARKS if v[k]>285),None),
                         **{k+"_best_final_gap":official[k,"Best"]-official[k,"Final"] for k in "SL"}))
    average=[]
    for cond in CONDITIONS:
        for step in MARKS:
            subset=[r for r in curves if r["condition"]==cond and r["step"]==step]
            assert len(subset)==3
            out=dict(run=cond,step=step,sd=pstdev(r["mean_score"] for r in subset))
            for key in ("mean_score","kills","seconds","fire","q","mc","clear1"):
                out[key]=mean(r[key] for r in subset)
            if cond!="R1":
                factor=16 if cond=="R3" else 1
                out.update(q_raw=out["q"]*factor,mc_raw=out["mc"]*factor)
            average.append(out)
    export("curves",curves)
    export("average",average)
    export("stability",rows)
    return rows,average


def traces(games):
    refs=representatives(RUNS,games,RESULT,"O1",REWARDS)
    # A fixed game and training seed, irrespective of score.
    for scheme,run in [("R0","D1-S1"),("R1","D1-R1-S1"),("R3","D1-R3-S1")]:
        path=folder(run)/"1000000.npz"
        g=episode((path,STEPS,"L",31000000,scheme))
        save_trace(RESULT/"paired"/(scheme+".json"),g,run,path)
    return refs


def report(official,independent,progress=None):
    def tick(i):
        if progress:
            progress.tick(i)
    _,_,timing,games=collect(RUNS,RESULT,"O1",REWARDS)
    for run in RUNS:
        for row in read(folder(run)/"games.json"):
            assert row["reward"]==REWARDS[run]
            assert row["reward_sum"]==(row["events"] if row["reward"]=="R1" else row["score"]/16)
    export("timing",timing)
    td,hist=td_tables()
    tick(1)
    groups,models,thresholds=comparisons(official,independent)
    stable,avg=stability(models)
    tick(2)
    from .plots import plots
    plots(groups,avg,hist,thresholds)
    tick(3)
    refs=traces(games)
    save(RESULT/"summary.json",dict(groups=groups,models=models,stability=stable,td=td,average=avg,
         reach=thresholds,timing=timing,representatives=refs,
         mc_error_max=max(r.get("mc_error",0) for r in official)))
    tick(4)


if __name__=="__main__":
    report(read(RESULT/"verified.json"),read(RESULT/"independent.json"))
