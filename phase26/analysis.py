"""Paired validation and score comparisons for late learning rates."""
from collections import defaultdict
from statistics import mean,pstdev

from phase20.analysis import table,collect,representatives
from phase20.common import read,save,STEPS,MARKS
from phase20.evaluate import episode,save_trace
from phase20.plot import graph
from phase23.analysis import performance,reach,value_stats,learning,diagnostics
from . import ALL,RUNS,RESULT,WORK,INDEPENDENT,folder,label,SCHEDULES,rate

LABELS={r:label(r) for r in ALL}
GROUPS=list(dict.fromkeys(LABELS.values()))
LR_RUNS=[r for r in ALL if label(r) in SCHEDULES]
SERIES={"LR0":("#315d9c","6 4"),"LR1":("#007b64",""),"LR2":("#c04613","")}
ACTIONS=["idle","fire_only","left","right","left_fire","right_fire"]


def export(name,rows):
    keys=dict.fromkeys(k for r in rows for k in r)
    table(name,[dict(keys,**r) for r in rows],RESULT)


def inputs():
    timing,official=[],[]
    for run in ALL:
        d=folder(run)
        _,_,times,games=collect([d.name],d.parent,"O1",{d.name:"R0"},4 if run.startswith("T1") else 1)
        done=read(d/"done.json")
        timing.append(dict(times[0],run=run,confirmed=done.get("confirmed",STEPS),pending=done.get("pending",0)))
        official.extend(dict(g,run=run) for g in games)
    return timing,official


def accuracy(part):
    for i in range(4):
        rows=[g["bins"][i] for g in part]
        out={k:sum(r[k] for r in rows) for k in ("launches","hits","frames","wall","miss")}
        n=out["launches"]
        yield dict(low=rows[0]["lo"],high=rows[0]["hi"],**out,
                   accuracy=out["hits"]/n if n else None,wall_rate=out["wall"]/n if n else None,
                   miss_rate=out["miss"]/n if n else None,flight_frames=out["frames"]/out["hits"] if out["hits"] else None)


def compare(official,frames,chosen):
    raw=defaultdict(list)
    for ds,rows in (("formal",official),("independent",read(RESULT/"independent.json"))):
        for g in rows:
            raw[ds,g["run"],g["step"],g["kind"]].append(g)
    models,groups,thresholds,values,bins=[],[],[],[],[]
    for ds in ("formal","independent"):
        for role in ("Final","Best","BestNonzero"):
            for kind in "SL":
                for name in GROUPS:
                    key=dict(dataset=ds,role=role,condition=name,kind=kind)
                    joined,observed,part=[],[],[]
                    for run in [r for r in ALL if label(r)==name]+["all"]:
                        if run!="all":
                            step=chosen[run][role]
                            actual=chosen[run]["Best"] if role=="BestNonzero" else step
                            rows=raw[ds,run,actual,kind]
                            replay=frames[ds,run,actual,kind]
                            if ds=="independent":
                                assert [g["seed"] for g in rows]==list(INDEPENDENT[kind])
                            assert rows and [g["seed"] for g in rows]==[g["seed"] for g in replay]
                            joined.extend(rows)
                            observed.extend(replay)
                        else:
                            rows,replay=joined,observed
                        m=performance(rows)
                        m.update(edge=m["left_edge"]+m["right_edge"],move=m["left_move"]+m["right_move"])
                        shot=list(accuracy(replay))
                        bins.extend(dict(**key,run=run,**r) for r in shot)
                        m.update(**{k:shot[0][k] for k in ("launches","hits","accuracy","flight_frames")})
                        values.append(dict(**key,run=run,**value_stats([g["values"] for g in rows])))
                        if run!="all":
                            part.append(m)
                            models.append(dict(**key,run=run,step=step,**m))
                        else:
                            for k in ("fire","left_move","right_move","move","edge","left_edge","right_edge",
                                      "kills_per_min",*[f"a{i}" for i in range(6)]):
                                m[k]=mean(r[k] for r in part)
                            groups.append(dict(**key,seed_sd=pstdev(r["mean_score"] for r in part),**m))
                            if kind=="S":
                                thresholds.extend(reach(rows,key))
    return models,groups,thresholds,values,bins


def stability(official,models,chosen):
    stable,curve,avg=learning(ALL,official,models,LABELS,folder)
    for r in stable+curve:
        r["condition"]=r.pop("loss_id")
    for r in stable:
        run=r["run"]
        points={g["step"]:g["mean_score"] for g in curve if g["run"]==run}
        r.update(at70=points[700000],at90=points[900000],best_nonzero=chosen[run]["BestNonzero"],
                 best_after_updates=chosen[run]["after_updates"],drop_rate=r["peak_final_gap"]/r["best"],
                 late_mean=mean(v for k,v in points.items() if k>=700000),
                 change_after50=points[STEPS]-points[500000],change_after90=points[STEPS]-points[900000])
        for limit in (285,400,500):
            r[f"first_{limit}"]=next((k for k,v in points.items() if v>=limit),None)
    summary=[]
    for name in GROUPS:
        part=[r for r in stable if r["condition"]==name]
        keys=("at10","at20","at50","at70","at90","at100","best","peak_final_gap","drop_rate","late_mean",
              "late_sd","normalized_auc","change_after50","change_after90")
        summary.append(dict(condition=name,**{k:mean(r[k] for r in part) for k in keys},
                            **{k+"_sd":pstdev(r[k] for r in part) for k in keys}))
    return stable,summary,curve,avg


def decline(frames,chosen):
    data=[]
    for run in LR_RUNS:
        for step in MARKS:
            rows=frames["validation",run,step,"V"]
            assert [g["seed"] for g in rows]==list(range(20000000,20000020))
            n=sum(r["steps"] for r in rows)
            action={a:sum(r["counts"][i] for r in rows)/n for i,a in enumerate(ACTIONS)}
            weighted=lambda k:sum(r[k]*r["steps"] for r in rows)/n
            hits=[r["first_hit"] for r in rows if r["first_hit"] is not None]
            shot=next(accuracy(rows))
            data.append(dict(run=run,step=step,best=step==chosen[run]["Best"],
                **{k:mean(r[k] for r in rows) for k in ("score","seconds","kills","launches","nearby","longest_gap")},
                hit_n=len(hits),first_hit=mean(hits) if hits else None,
                fire=sum(r["instructions"] for r in rows)/n,edge=sum(r["edge"] for r in rows)/n,
                left_move=action["left"]+action["left_fire"],right_move=action["right"]+action["right_fire"],
                accuracy=shot["accuracy"],total_launches=shot["launches"],total_hits=shot["hits"],
                dominant=max(action,key=action.get),dominant_rate=max(action.values()),**action,
                q=weighted("q"),spread=weighted("spread"),margin=weighted("margin"),
                **{"q_"+a:sum(g["action_q"][i]*g["steps"] for g in rows)/n for i,a in enumerate(ACTIONS)}))
    return data


def updates():
    samples,stats,series=[],[],[]
    for run in LR_RUNS:
        code=label(run)
        data=read(folder(run)/"updates.json",[])
        samples.extend(dict(run=run,**r) for r in data)
        windows=read(folder(run)/"td.json")
        for end in range(100000,STEPS+1,100000):
            rows=[g for g in data if end-100000<g["step"]<=end]
            td=[g for g in windows if end-100000<g["step"]<=end]
            stats.append(dict(run=run,condition=code,step=end,n=len(rows),lr=rate(SCHEDULES[code],end),
                grad_norm=mean(r["grad_norm"] for r in td),clip_rate=mean(r["clip_rate"] for r in td),
                mae=mean(r["all"]["mae"] for r in td),
                **{k:mean(r[k] for r in rows) if rows else None for k in
                   ("weight_norm","delta_norm","relative","target_distance")}))
    for code in SCHEDULES:
        for step in range(100000,STEPS+1,100000):
            part=[r for r in stats if r["condition"]==code and r["step"]==step]
            series.append(dict(run=code,step=step,**{k:mean(r[k] for r in part) if part[0][k]!=None else None
                  for k in ("lr","grad_norm","clip_rate","mae","weight_norm","delta_norm","relative","target_distance")}))
    export("updates",samples)
    export("update_windows",stats)
    return series


def plots(groups,avg,series,stability,behavior):
    s3=[dict(r,run=label(r["run"])) for r in behavior if r["run"].endswith("S3")]
    graph(RESULT/"s3.svg",s3,"学習seed S3　共通検証20試合　／　観測できた被弾候補のみ集計",
          [("score","平均点",False),("seconds","平均生存秒数",False),("fire","射撃指示率",True),
           ("launches","平均発射候補数",False),("accuracy","推定命中率",True),
           ("first_hit","初回被弾候補までの平均秒数",False),("margin","上位2行動のQ値差",False)],SERIES)
    graph(RESULT/"learning.svg",[r for r in avg if r["run"] in SERIES],"検証20試合・3学習seed平均　／　実環境手数",
          [("mean_score","平均点",False),("kills","平均撃破数",False),("sd","学習seed間の標準偏差",False)],SERIES)
    rows=[dict(r,lr_micro=r["lr"]*1e6,relative_ppm=r["relative"]*1e6 if r["relative"] else None) for r in series]
    graph(RESULT/"updates.svg",rows,"10万手区間の実測値　／　LR0の更新量は未測定",
          [("lr_micro","区間末の学習率 × 100万",False),("grad_norm","クリップ前の勾配ノルム",False),
           ("clip_rate","クリップ率",True),("mae","平均絶対TD誤差",False),
           ("weight_norm","更新直前のパラメータノルム",False),("delta_norm","Adam適用前後の差のノルム",False),
           ("relative_ppm","更新量 ÷ パラメータノルム × 100万",False),
           ("target_distance","更新直後のオンライン網とTarget網の距離",False)],SERIES)
    rows=[]
    for r in groups:
        if r["role"]=="BestNonzero":
            continue
        ds=r["dataset"]+r["kind"]
        rows.append(dict(run=r["role"],step=GROUPS.index(r["condition"]),
                    **{key:r["mean_score"] if key==ds else None for key in
                       ("formalS","formalL","independentS","independentL")}))
    graph(RESULT/"scores.svg",rows,"6条件の生得点　／　各条件3学習seedの平均",
          [("formalS","正式 S",False),("formalL","正式 L",False),("independentS","独立 S",False),
           ("independentL","独立 L",False)],{"Final":("#315d9c",""),"Best":("#007b64","6 4")},dict(enumerate(GROUPS)))
    graph(RESULT/"stability.svg",[dict(r,run="平均",step=i) for i,r in enumerate(stability)],
          "検証成績の安定性　／　3ランの平均",[("peak_final_gap","BestからFinalへの低下点",False),
          ("late_mean","70〜100万手の平均点",False),("late_sd","70〜100万手の標準偏差",False),
          ("normalized_auc","正規化学習曲線面積",False)],{"平均":("#007b64","")},dict(enumerate(GROUPS)))


def traces(official,chosen):
    refs=representatives(RUNS,official,RESULT,"O1",dict.fromkeys(RUNS,"R0"),folder)
    for run in LR_RUNS:
        final=folder(run)/"1000000.npz"
        same=episode((final,STEPS,"L",31000000))
        save_trace(RESULT/"paired"/f"{run}-L.json",same,run,final)
        steps={STEPS,900000,200000,chosen[run]["Best"]}
        for step in steps:
            model=folder(run)/f"{step:07d}.npz"
            g=episode((model,step,"V",20000000))
            save_trace(RESULT/"paired"/f"{run}-{step:07d}.json",g,run,model)
    for key in ("score","seconds","kills"):
        row=max((g for g in official if g["kind"]!="V"),key=lambda g:g[key])
        run=row["run"]
        model=folder(run)/f'{row["step"]:07d}.npz'
        g=episode((model,row["step"],row["kind"],row["seed"]))
        name="all_formal_"+key
        save_trace(RESULT/"replays"/(name+".json"),g,run,model)
        refs[name]={k:row[k] for k in ("run","kind","step","seed","score","kills","clears","seconds")}
    independent=read(RESULT/"independent.json")
    picks={"highest":max(independent,key=lambda g:g["score"]),
           "perfect":next((g for g in independent if g["perfect_first"]),None)}
    for key,row in picks.items():
        if row is None:
            continue
        run=row["run"]
        model=folder(run)/f'{row["step"]:07d}.npz'
        g=episode((model,row["step"],row["kind"],row["seed"]))
        from hashlib import sha256
        assert sha256(g["moves"].encode()).hexdigest()==row["actions_sha256"]
        name="independent_"+key
        save_trace(RESULT/"replays"/(name+".json"),g,run,model)
        refs[name]={k:row[k] for k in ("run","kind","step","seed","score","kills","clears","seconds","lives")}
    save(RESULT/"representatives.json",refs)
    return refs


def report(progress=None):
    timing,official=inputs()
    chosen=read(RESULT/"selection.json")
    frames=defaultdict(list)
    for run in ALL:
        for r in read(WORK/run/"frames.json"):
            frames[r["dataset"],run,r["step"],r["kind"]].append(r)
    if progress:
        progress.tick(1)
    models,groups,thresholds,values,bins=compare(official,frames,chosen)
    stable,summary,curve,avg=stability(official,models,chosen)
    td,hist,risk=diagnostics(ALL,LABELS,folder,export)
    behavior=decline(frames,chosen)
    series=updates()
    if progress:
        progress.tick(2)
    for name,rows in (("timing",timing),("models",models),("groups",groups),("values",values),("reach",thresholds),
                      ("td",td),("behavior",behavior),("accuracy",bins),("curves",curve),("average",avg),
                      ("stability",stable),("stability_mean",summary),("update_mean",series)):
        export(name,rows)
    plots(groups,avg,series,summary,behavior)
    if progress:
        progress.tick(3)
    refs=traces(official,chosen)
    save(RESULT/"summary.json",dict(groups=groups,models=models,values=values,timing=timing,td=td,reach=thresholds,
         stability=stable,stability_mean=summary,average=avg,representatives=refs,accuracy=bins,
         behavior=behavior,updates=series))
    if progress:
        progress.tick(4)


if __name__=="__main__":
    report()
