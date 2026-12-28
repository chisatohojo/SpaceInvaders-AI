"""Analysis uses only frozen policies and completed games."""
from collections import defaultdict
from statistics import mean,pstdev
import numpy as np

from phase20.analysis import table
from phase20.common import read,save
from phase20.evaluate import save_trace
from phase20.plot import graph
from phase23.analysis import performance,reach,value_stats
from phase26.analysis import accuracy
from . import RESULT,WORK,RUNS,BASE,LIMIT,MILLIONS,MARKS,model

COLORS={**{r[-2:]:(c,"") for r,c in zip(RUNS,("#2165a8","#c04613","#007b64"))},
        "平均":("#162842","6 4")}
TICKS={k*500000:f"{k*50}万" for k in range(11)}


def collect():
    groups=defaultdict(list)
    best={}
    for run in RUNS:
        d=RESULT/run
        best[run]=read(d/"selection.json")["best"]
        for g,m,f in zip(read(d/"games.json"),read(WORK/run/"moves.json"),read(WORK/run/"frames.json"),strict=True):
            assert g["seed"]==f["seed"] and g["steps"]==len(m)
            key=g["dataset"],g["kind"],g["step"],run
            groups[key].append(dict(g,moves=m,frame=f))
    return groups,best


def compare(groups,best,runs=RUNS):
    scores,shots,thresholds,values=[],[],[],[]
    for ds in ("validation","formal","independent"):
        for k in ("V" if ds=="validation" else "SL"):
            for role in (MARKS if k=="V" else (*MILLIONS,"Best")):
                parts=[]
                combined=[]
                for run in (*runs,"all"):
                    s=best.get(run) if role=="Best" else role
                    rows=combined if run=="all" else groups[ds,k,s,run]
                    key=dict(dataset=ds,kind=k,role=role,step=s,run=run)
                    m=performance(rows)
                    if run!="all":
                        parts.append(m)
                        combined.extend(rows)
                    else:
                        for metric in ("left_move","right_move","fire","left_edge","right_edge","kills_per_min"):
                            m[metric]=mean(x[metric] for x in parts)
                    frames=[g["frame"] for g in rows]
                    times=[g["first_hit"] for g in frames if g["first_hit"] is not None]
                    bins=list(accuracy(frames))
                    scores.append(dict(**key,**m,seed_sd=pstdev(x["mean_score"] for x in parts) if run=="all" else None,
                        max_stage=max(g["stage"] for g in rows),edge=m["left_edge"]+m["right_edge"],
                        first_hit_s=mean(times) if times else None,first_hit_n=len(times),
                        launches=mean(g["launches"] for g in frames),accuracy=bins[0]["accuracy"],
                        nearby=mean(g["nearby"] for g in frames),ground_candidates=sum(g["ground"] for g in frames)))
                    shots.extend(dict(**key,**r) for r in bins)
                    thresholds.extend(reach(rows,key))
                    values.append(dict(**key,**value_stats([r["values"] for r in rows])))
    return dict(scores=scores,accuracy=shots,reach=thresholds,values=values)


def stability(rows,runs=RUNS):
    out=[]
    for run in (*runs,"all"):
        curve=[r for r in rows if r["kind"]=="V" and r["run"]==run]
        steps=[r["step"] for r in curve]
        scores=[r["mean_score"] for r in curve]
        i=steps.index(BASE)
        best=scores.index(max(scores))
        peak,trough=max(((a,b) for b in range(i+1,len(scores)) for a in range(i,b)),
                        key=lambda ab:scores[ab[0]]-scores[ab[1]])
        recovery=max(range(trough,len(scores)),key=scores.__getitem__)
        auc=float(np.trapezoid(scores,steps))
        later=float(np.trapezoid(scores[i:],steps[i:]))
        out.append(dict(run=run,best_step=steps[best],best=scores[best],final=scores[-1],
            loss_from_best=scores[best]-scores[-1],loss_rate=1-scores[-1]/scores[best],
            auc=auc,normalized_auc=auc/LIMIT,extension_auc=later/(LIMIT-BASE),
            late_mean=mean(scores[-11:]),late_sd=pstdev(scores[-11:]),
            peak_step=steps[peak],peak=scores[peak],trough_step=steps[trough],trough=scores[trough],
            recovery_step=steps[recovery],recovery=scores[recovery],
            **{f"first_{t}":next((s for s,v in zip(steps,scores) if v>=t),None) for t in (400,500)}))
    return out


def learning():
    samples=[]
    for run in RUNS:
        td=read(RESULT/run/"td.json")
        updates=read(RESULT/run/"updates.json")
        assert len(td)==499 and len(updates)==4990
        for step in MARKS:
            if step<100000:
                continue
            a=[x for x in td if step-100000<x["step"]<=step]
            b=[x for x in updates if step-100000<x["step"]<=step]
            samples.append(dict(run=run,step=step,updates=sum(x["updates"] for x in a),samples=len(b),
                td_abs=mean(x["all"]["mae"] for x in a),linear=mean(x["all"]["linear_rate"] for x in a),
                **{k:mean(x[k] for x in a) for k in ("loss","grad_norm","clip_rate")},
                **{k:mean(x[k] for x in b) for k in ("lr","weight_norm","delta_norm","relative","target_distance")}))
    return samples


def paired(groups,best):
    """Pair game seeds within each training replicate. Never pool selection with tests."""
    for run in RUNS:
        for ds in ("formal","independent"):
            for kind in "SL":
                base=groups[ds,kind,BASE,run]
                for role in (*MILLIONS[1:],"Best"):
                    s=best[run] if role=="Best" else role
                    target=groups[ds,kind,s,run]
                    if [g["seed"] for g in base]!=[g["seed"] for g in target]:
                        raise ValueError("Unpaired evaluation")
                    delta={k:[y[k]-x[k] for x,y in zip(base,target,strict=True)]
                           for k in ("score","seconds","kills","kill_points","other_points")}
                    yield dict(run=run,dataset=ds,kind=kind,role=role,step=s,n=len(base),
                               wins=sum(x>0 for x in delta["score"]),ties=delta["score"].count(0),
                               losses=sum(x<0 for x in delta["score"]),sd=pstdev(delta["score"]),
                               **{k:mean(v) for k,v in delta.items()})


def plots(data):
    def draw(name,rows,title,panels,ticks=TICKS):
        prepared=[dict(r,run="平均" if r["run"]=="all" else r["run"][-2:]) for r in rows]
        graph(RESULT/(name+".svg"),prepared,title,panels,
              {k:c for k,c in COLORS.items() if any(r["run"]==k for r in prepared)},ticks)
    series=[r for r in data["scores"] if r["kind"]=="V"]
    draw("learning",series,"検証20試合　／　各学習seedと平均",
         [("mean_score","平均生得点",False),("seconds","生存時間（秒）",False),("kills","平均撃破数",False)])
    for ds,label in [("formal","正式"),("independent","独立")]:
        rows=[r for r in data["scores"] if r["dataset"]==ds and r["role"]!="Best"]
        ticks={s:f"{s//10000}万" for s in MILLIONS}
        for k in "SL":
            draw(ds+k,[r for r in rows if r["kind"]==k],label+"評価 "+k+"　／　100万手ごとの比較",
                [("mean_score","平均生得点",False),("seconds","生存時間（秒）",False),
                 ("kills_per_min","毎分撃破数",False),("accuracy","推定命中率",True),
                 ("first_hit_s","初回被弾候補まで（秒）",False)],ticks)
    draw("updates",data["learning"],"10万手ごとの学習中の実測値",
        [("td_abs","平均絶対TD誤差",False),("grad_norm","平均勾配ノルム",False),
         ("clip_rate","勾配クリップ率",True),("weight_norm","重みノルム",False),
         ("delta_milli","更新量 × 1,000",False)])


def report(p):
    groups,best=collect()
    p.tick(1)
    data=compare(groups,best)
    data["paired"]=list(paired(groups,best))
    data["stability"]=stability(data["scores"])
    data["learning"]=[dict(x,delta_milli=x["delta_norm"]*1000) for x in learning()]
    p.tick(2)
    for name,rows in data.items():
        table(name,rows,RESULT)
    plots(data)
    save(RESULT/"summary.json",data)
    p.tick(3)
    from .traces import traces
    traces(p,groups,data["stability"])
