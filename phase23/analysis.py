"""Aggregate only Phase 2.3 replicates; Phase 2.0 enters solely as an audit/reference."""
from collections import Counter
from math import sqrt,isclose
from statistics import mean,median,pstdev
import numpy as np

from phase20 import common as old
from phase20.analysis import collect,table,representatives
from phase20.common import LOSSES,STEPS,MARKS,read,save
from phase20.evaluate import episode,save_trace,moments,summary,loss_of
from phase21.analysis import THRESHOLDS
from phase22.td import EDGES
from . import RESULT,WORK,RUNS,INDEPENDENT

LABELS={run:run.split("-")[1] for run in RUNS}


def export(name,rows):
    keys=dict.fromkeys(k for row in rows for k in row)
    table(name,[dict(keys,**row) for row in rows],RESULT)


def replication(run):
    oldrun=run.replace("-L0-","-")
    a,b=RESULT/run,old.RESULT/oldrun
    models=[]
    for step in MARKS:
        with np.load(a/f"{step:07d}.npz") as actual,np.load(b/f"{step:07d}.npz") as ref:
            diff=max(float(abs(actual[k]-ref[k]).max()) for k in ref)
            models.append(dict(step=step,max_abs_error=diff,match=diff==0))
    past,current=read(b/"games.json"),read(a/"games.json")
    previous_moves=read(old.ROOT/oldrun/"moves.json")
    if previous_moves is None:
        previous_moves=[episode((b/f'{g["step"]:07d}.npz',g["step"],g["kind"],g["seed"]))["moves"]
                        for g in past]
    new_moves=read(WORK/run/"moves.json")
    if new_moves is None:
        new_moves=read(max(WORK.glob("review-*"))/run/"moves.json")
    va,vb=read(a/"curve.json"),read(b/"curve.json")
    return dict(run=run,previous=oldrun,models=models,validation=[r["mean_score"] for r in va]==[r["mean_score"] for r in vb],
                evaluation=read(a/"formal.json")==read(b/"formal.json"),
                episodes=read(a/"episodes.json")==read(b/"episodes.json"),
                games=len(current),game_stats=[{k:r[k] for k in past[0]} for r in current]==past,
                actions=sum(map(len,new_moves)),action_sequences=new_moves==previous_moves)


def value_stats(parts):
    n=sum(x["n"] for x in parts)
    def avg(k):
        return sum(x[k] for x in parts)/n
    q,mc=avg("q"),avg("mc")
    varq=max(0,avg("qq")-q*q)
    varm=max(0,avg("mm")-mc*mc)
    return dict(samples=n,q=q,mc=mc,bias=q-mc,mae=avg("abs_error"),rmse=sqrt(avg("squared_error")),
                correlation=(avg("qm")-q*mc)/sqrt(varq*varm) if varq*varm else None)


def performance(rows):
    m=summary(rows)
    for key in ("kind","step","q","mc"):
        del m[key]
    m.update(kills_per_min=m["kills"]*60/m["seconds"],kill_points=mean(g["kill_points"] for g in rows),
             other_points=mean(g["other_points"] for g in rows),
             perfect_count=sum(g["perfect_first"] for g in rows),timeouts=sum(g["reason"]=="time_limit" for g in rows),
             **{f"n_clear{i}":sum(g["clears"]>=i for g in rows) for i in (1,2,3)})
    return m


def reach(rows,key):
    counts={k:sum(g["kills"]>=k for g in rows) for k in THRESHOLDS}
    assert counts[36]==sum(g["clears"]>=1 for g in rows)
    for a,b in [(0,k) for k in THRESHOLDS]+[(18,30),(30,36),(33,36),(35,36)]:
        n=counts[a] if a else len(rows)
        yield dict(**key,start=a,end=b,n=n,count=counts[b],rate=counts[b]/n if n else None)


def location(run):
    return RESULT/run


def aggregate(runs,official,independent,matched,labels=LABELS,seeds=INDEPENDENT,folder=location):
    models,groups,thresholds,values=[],[],[],[]
    for dataset,role,data in [("formal","Final",official),("formal","Best",official),
                              ("independent","Final",independent)]:
        for kind in "SL":
            for lid in dict.fromkeys(labels.values()):
                key=dict(dataset=dataset,role=role,kind=kind,loss_id=lid)
                part=[]
                joined=[]
                for run in runs:
                    if labels[run]!=lid:
                        continue
                    step=STEPS if role=="Final" else read(folder(run)/"selection.json")["best"]
                    rows=[r for r in data if r["run"]==run and r["kind"]==kind and r["step"]==step]
                    if dataset=="independent":
                        assert [r["seed"] for r in rows]==list(seeds[kind])
                    assert all(labels[r["run"]]==lid and r["reward"]=="R0" and
                               r["score"]==r["reward_sum"]==r["kill_points"]+r["other_points"] for r in rows)
                    m=performance(rows)
                    part.append(m)
                    models.append(dict(**key,run=run,step=step,**m))
                    joined.extend(rows)
                    values.append(dict(**key,run=run,**value_stats([r["values"] for r in rows])))
                if not part:
                    continue
                # Use pooled median/max/SD, equal-weight per-run action rates.
                out=performance(joined)
                for k in ("fire","left_edge","right_edge","left_move","right_move","kills_per_min",
                          "a0","a1","a2","a3","a4","a5"):
                    out[k]=mean(r[k] for r in part)
                groups.append(dict(**key,runs=len(part),seed_sd=pstdev(r["mean_score"] for r in part),**out))
                values.append(dict(**key,run="all",**value_stats([r["values"] for r in joined])))
                if kind=="S":
                    thresholds.extend(reach(joined,key))
    for lid in dict.fromkeys(labels.values()):
        names=[run for run in runs if labels[run]==lid]
        if not names:
            continue
        for run in names+["all"]:
            part=[g for g in matched if g["run"] in names and (run=="all" or g["run"]==run)]
            assert len(part)==(len(names) if run=="all" else 1)*100
            values.append(dict(dataset="matched",role="Final",kind="L",run=run,loss_id=lid,
                         **value_stats([moments([g["q"] for g in part],[g["mc"] for g in part])])))
    return models,groups,thresholds,values


def learning(runs,official,models,labels=LABELS,folder=location):
    stable,curve,avg=[],[],[]
    for run in runs:
        points=read(folder(run)/"curve.json")
        lid=labels[run]
        for r in points:
            part=[g["values"] for g in official if g["run"]==run and g["kind"]=="V" and g["step"]==r["step"]]
            curve.append(dict(r,run=run,loss_id=lid,**value_stats(part)))
        v={r["step"]:r["mean_score"] for r in points}
        late=[x for k,x in v.items() if k>=700000]
        best=max(v,key=v.get)
        area=sum((b-a)*(v[b]+v[a])/2 for a,b in zip(MARKS,MARKS[1:]))
        formal={(r["kind"],r["role"]):r["mean_score"] for r in models
                if r["run"]==run and r["dataset"]=="formal"}
        stable.append(dict(run=run,loss_id=lid,at10=v[100000],at20=v[200000],at50=v[500000],at100=v[STEPS],
               best_step=best,best=v[best],peak_final_gap=v[best]-v[STEPS],late_sd=pstdev(late),
               late_min=min(late),late_max=max(late),auc=area,normalized_auc=area/STEPS,
               worst_drop=max(v[a]-v[b] for a,b in zip(MARKS[2:],MARKS[3:])),
               first_over285=next((k for k in MARKS if v[k]>285),None),
               first_500=next((k for k in MARKS if v[k]>=500),None),
               **{k+"_best_final_gap":formal[k,"Best"]-formal[k,"Final"] for k in "SL"}))
    for lid in dict.fromkeys(labels.values()):
        for step in MARKS:
            rows=[r for r in curve if r["loss_id"]==lid and r["step"]==step]
            if not rows:
                continue
            vs=value_stats([g["values"] for g in official if labels[g["run"]]==lid
                            and g["kind"]=="V" and g["step"]==step])
            avg.append(dict(run=lid,step=step,sd=pstdev(r["mean_score"] for r in rows),**vs,
                   **{k:mean(r[k] for r in rows) for k in ("mean_score","kills","seconds","fire","clear1")}))
    return stable,curve,avg


def diagnostics(runs,labels=LABELS,folder=location,write=export):
    blocks,totals,hist,risk=[],[],[],[]
    categories=("all","scored","zero","regular","bonus","other")
    for run in runs:
        windows=read(folder(run)/"td.json")
        assert [w["step"] for w in windows]==list(range(20000,STEPS+1,10000))
        expected_loss=read(folder(run)/"config.json")["loss_id"]
        for w in windows:
            assert w["updates"]==2500 and w["loss_id"]==expected_loss
            assert w["all"]["n"]==80000==w["scored"]["n"]+w["zero"]["n"]
            assert w["scored"]["n"]==sum(w[k]["n"] for k in categories[3:])
            assert isclose(w["loss"],w["all"]["loss"],rel_tol=1e-5,abs_tol=1e-8)
            for group in categories:
                fields={k:v for k,v in w.items() if k not in (*categories,"loss")}
                fields["condition"]=labels[run]
                blocks.append(dict(run=run,group=group,**fields,batch_loss=w["loss"],**w[group]))
        risk.append(dict(run=run,**{k:max(w[k] for w in windows)
                    for k in ("grad_max","q_abs_max","batch_loss_max","clip_rate","loss")},
                    max_q_jump=max(b["all"]["q"]-a["all"]["q"] for a,b in zip(windows,windows[1:])),
                    max_loss_jump=max(b["loss"]-a["loss"] for a,b in zip(windows,windows[1:]))))
    for label in [*runs,*dict.fromkeys(labels.values())]:
        for group in categories:
            part=[r for r in blocks if label in (r["run"],r["condition"]) and r["group"]==group and r["n"]]
            n=sum(r["n"] for r in part)
            out=dict(name=label,group=group,n=n)
            if n:
                for k in ("td","mae","q","target","loss","derivative","batch_derivative","positive","negative"):
                    out[k]=sum(r[k]*r["n"] for r in part)/n
                for k in ("median","p95","p99"):
                    out[k+"_window_mean"]=mean(r[k] for r in part)
                out.update(maximum=max(r["maximum"] for r in part),
                           linear_rate=sum(r["linear"] for r in part)/n if part[0]["beta"] else None,
                           rate1=sum(r["above1"] for r in part)/n,rate16=sum(r["above16"] for r in part)/n)
                if group=="all":
                    updates=sum(r["updates"] for r in part)
                    clipped=sum(r["clipped"] for r in part)
                    out.update(updates=updates,clipped=clipped,clip_rate=clipped/updates,
                               grad_mean=mean(r["grad_norm"] for r in part),grad_max=max(r["grad_max"] for r in part))
                if label in labels.values():
                    for field in ("histogram","derivative_histogram"):
                        bins=np.sum([r[field] for r in part],axis=0)
                        assert sum(bins)==n
                        hist.extend(dict(run=label,step=i,group=group,field=field,lower=e,count=int(c),rate=int(c)/n)
                                    for i,(e,c) in enumerate(zip(EDGES,bins)))
            totals.append(out)
    write("windows",[{k:v for k,v in r.items() if not k.endswith("histogram")} for r in blocks])
    write("histogram",hist)
    write("risk",risk)
    return totals,hist,risk


def report(progress=None):
    def tick(i):
        if progress:
            progress.tick(i)
    runs=[r for r in RUNS if (RESULT/r/"done.json").exists()]
    rewards=dict.fromkeys(runs,"R0")
    _,_,timing,official=collect(runs,RESULT,"O1",rewards)
    for run in runs:
        assert all(loss_of(RESULT/run/f"{step:07d}.npz")==LABELS[run] for step in MARKS)
    replica=[replication(r) for r in runs if LABELS[r]=="L0"]
    save(RESULT/"replication.json",replica)
    td,hist,risk=diagnostics(runs)
    tick(1)
    models,groups,thresholds,values=aggregate(runs,official,read(RESULT/"independent.json"),read(RESULT/"matched.json"))
    stable,curve,avg=learning(runs,official,models)
    for name,rows in (("models",models),("groups",groups),("values",values),("timing",timing),("td",td),
                      ("curves",curve),("average",avg),("stability",stable),("reach",thresholds)):
        export(name,rows)
    tick(2)
    from .plots import plots
    plots(groups,avg,hist,thresholds)
    tick(3)
    refs=representatives(runs,official,RESULT,"O1",rewards)
    peak=refs["formal_highest"]["score"]
    ties=[g for g in official if g["kind"]!="V" and g["score"]==peak]
    for index,g in enumerate(ties[1:],2):
        path=RESULT/g["run"]/f'{g["step"]:07d}.npz'
        row=episode((path,g["step"],g["kind"],g["seed"]))
        name=f"formal_highest_{index}"
        save_trace(RESULT/"replays"/(name+".json"),row,g["run"],path)
        refs[name]={k:g[k] for k in refs["formal_highest"]}
    save(RESULT/"representatives.json",refs)
    for run in runs:
        if run.endswith("S1"):
            path=RESULT/run/"1000000.npz"
            row=episode((path,STEPS,"L",31000000))
            save_trace(RESULT/"paired"/(LABELS[run]+".json"),row,run,path)
    save(RESULT/"summary.json",dict(groups=groups,models=models,values=values,timing=timing,td=td,
         reach=thresholds,stability=stable,average=avg,risk=risk,representatives=refs,
         endings=Counter(r["reason"] for r in official)))
    tick(4)


if __name__=="__main__":
    report()
