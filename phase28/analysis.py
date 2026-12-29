"""Pair training seeds and retain game-level denominators. No selection by independent scores."""
from collections import defaultdict
from statistics import mean,pstdev
import numpy as np
from phase20.analysis import table
from phase20.common import read,save
from phase20.plot import graph
from phase27.analysis import compare,stability,TICKS
from . import ALL,RUNS,WORK,RESULT,LIMIT,MILLIONS,MARKS,folder,model
from .diagnostics import reduce_frames

SERIES={"M0":("#315d9c","6 4"),"M1":("#007b64","")}


def collect(runs):
    groups=defaultdict(list)
    best={}
    for run in runs:
        d=RESULT/run
        best[run]=read(d/"selection.json")["best"]
        for g,m,f in zip(read(d/"games.json"),read(WORK/run/"moves.json"),read(WORK/run/"frames.json"),strict=True):
            assert g["seed"]==f["seed"] and g["steps"]==len(m)
            key=g["dataset"],g["kind"],g["step"],run
            groups[key].append(dict(g,moves=m,frame=f))
    return groups,best


def diagnostics(groups,best,runs):
    states,bins,lives=[],[],[]
    for ds in ("validation","formal","independent"):
        for kind in ("V" if ds=="validation" else "SL"):
            for role in (MARKS if kind=="V" else (*MILLIONS,"Best")):
                combined=[]
                for run in (*runs,"all"):
                    step=best.get(run) if role=="Best" else role
                    part=combined if run=="all" else [g["frame"] for g in groups[ds,kind,step,run]]
                    if run!="all":
                        combined.extend(part)
                    s,h,l=reduce_frames(part,dict(dataset=ds,kind=kind,run=run,step=step,role=role))
                    states.extend(s)
                    bins.extend(h)
                    lives.append(l)
    return dict(situations=states,histogram=bins,lives=lives)


def stability_metrics(scores,runs):
    rows=stability(scores,runs)
    blocks=[]
    for r in rows:
        curve=[g for g in scores if g["kind"]=="V" and g["run"]==r["run"]]
        scores_at=[g["mean_score"] for g in curve]
        a,b=max(((i,j) for j in range(1,len(curve)) for i in range(j)),key=lambda ij:scores_at[ij[0]]-scores_at[ij[1]])
        peak,trough=curve[a],curve[b]
        later=curve[b:]
        recovery=next((g for g in later if g["mean_score"]>=peak["mean_score"]),None)
        rebound=max(later,key=lambda g:g["mean_score"])
        r.update(max_drop=peak["mean_score"]-trough["mean_score"],before=peak["step"],after=trough["step"],
                 rebound=rebound["step"],recovered=recovery["step"] if recovery else None,
                 recovery_steps=recovery["step"]-trough["step"] if recovery else None)
        for end in MILLIONS:
            block=[x for x in curve if end-1000000<x["step"]<=end and x["step"]%100000==0]
            blocks.append(dict(run=r["run"],step=end,mean=mean(x["mean_score"] for x in block),
                               sd=pstdev(x["mean_score"] for x in block)))
    return dict(stability=rows,blocks=blocks)


def gradients(runs):
    stats,layers=[],[]
    for run in runs:
        d=folder(run)
        td=read(d/"td.json")
        samples=read(d/"updates.json")
        assert len(td)==499 and len(samples)==4990 and sum(t["updates"] for t in td)==1247500
        for step in MARKS:
            with np.load(model(run,step)) as f:
                for k in f.files:
                    if k.endswith(".weight"):
                        layers.append(dict(run=run,step=step,layer=k,norm=float(np.linalg.norm(f[k].astype(float)))))
            if step<100000:
                continue
            sub=[g for g in td if step-100000<g["step"]<=step]
            batch=[g for g in samples if step-100000<g["step"]<=step]
            keys=("delta_norm","weight_norm","relative","target_distance","v","adv_sd",
                  *(n+"_"+k for n in ("grad","shared","value","advantage") for k in ("pre","post")))
            stats.append(dict(run=run,step=step,n=len(batch),updates=sum(x["updates"] for x in sub),
               td=mean(x["all"]["mae"] for x in sub),loss=mean(x["loss"] for x in sub),
               grad_norm=mean(x["grad_norm"] for x in sub),clipped=sum(x["clipped"] for x in sub),
               clip_rate=mean(x["clip_rate"] for x in sub),
               **{k:mean(x[k] for x in batch) if k in batch[0] else None for k in keys}))
    return dict(learning=stats,layers=layers)


def paired(rows):
    keys=("mean_score","seconds","kills","kills_per_min","clear1","accuracy","first_hit_s")
    index={(g["dataset"],g["kind"],g["role"],g["run"][-2:]):g for g in rows if g["architecture"]=="M0"}
    for row in rows:
        if row["architecture"]=="M0":
            continue
        ds,k,r,s=row["dataset"],row["kind"],row["role"],row["run"][-2:]
        ref=index[ds,k,r,s]
        yield dict(dataset=ds,kind=k,role=r,replicate=s if s!="ll" else "all",m0=ref["step"],m1=row["step"],
            score_ratio=(row["mean_score"]/ref["mean_score"]-1) if ref["mean_score"] else None,
            **{x:row[x]-ref[x] if None not in (row[x],ref[x]) else None for x in keys})


def plots(data):
    def chart(name,title,rows,panels,ticks=TICKS):
        graph(RESULT/(name+".svg"),[dict(r,run=r["architecture"]) for r in rows],title,panels,SERIES,ticks)
    mean_scores=[r for r in data["scores"] if r["run"]=="all"]
    chart("learning","検証20試合・学習3seed平均",[r for r in mean_scores if r["kind"]=="V"],
          [("mean_score","平均点",False),("seed_sd","学習seed間の標準偏差",False),("seconds","平均生存秒数",False)])
    ticks={s:str(s//10000)+"万" for s in MILLIONS}
    for k in "SL":
        chart("independent"+k,"新規独立評価 "+k+"　各時点300試合",
              [r for r in mean_scores if r["dataset"]=="independent" and r["kind"]==k and r["role"]!="Best"],
              [("mean_score","平均点",False),("kills","撃破数",False),("seconds","生存秒数",False),
               ("clear1","第1面突破率",True)],ticks)
    chart("decomposition","独立耐久　行動平均と中心化した各行動の差",
          [r for r in data["situations"] if r["dataset"]=="independent" and r["run"]=="all"
           and r["kind"]=="L" and r["role"]!="Best" and r["situation"]=="all"],
          [("v","行動平均Q（M1はV）",False),("adv_sd","中心化Advantageの標準偏差",False),
           ("gap","上位2行動のQ値差",False)],ticks)
    avg=[]
    for arch in SERIES:
        for step in MARKS[3:]:
            part=[g for g in data["learning"] if g["step"]==step and g["architecture"]==arch]
            avg.append(dict(architecture=arch,step=step,delta=1000*mean(g["delta_norm"] for g in part),
                   **{k:mean(g[k] for g in part) for k in ("td","grad_norm","clip_rate")}))
    chart("updates","10万手区間の更新バッチ",
          avg,[("td","平均絶対TD誤差",False),("grad_norm","クリップ前の勾配ノルム",False),
               ("clip_rate","クリッピング率",True),("delta","実更新量 × 1,000",False)])


def report(p,review=False):
    data=defaultdict(list)
    for i,arch in enumerate(SERIES):
        runs=[r for r in ALL if r.startswith(arch)]
        groups,best=collect(runs)
        out=compare(groups,best,runs)
        out.update(stability_metrics(out["scores"],runs),**gradients(runs),**diagnostics(groups,best,runs))
        for name,rows in out.items():
            data[name].extend(dict(architecture=arch,**r) for r in rows)
        del groups,out
        p.tick(i+1)
    data["paired"]=list(paired(data["scores"]))
    compact={k:v for k,v in data.items() if k not in ("situations","histogram")}
    if review:
        assert read(RESULT/"summary.json")==compact
    for name,rows in data.items():
        table(name,rows,WORK if review else RESULT)
        if review:
            assert (WORK/(name+".csv")).read_bytes()==(RESULT/(name+".csv")).read_bytes()
    if not review:
        save(RESULT/"summary.json",compact)
        plots(data)
        from .figures import plot
        plot()
    p.tick(3)
    from .traces import traces
    traces(p,data["stability"],review)
